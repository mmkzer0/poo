//! Cleaning. Every item carries risks; each risk names the mode (standard, force, danger)
//! that may clean it anyway. Under all of that sits a floor no mode, mod or config lifts.

use crate::catalog::Catalog;
use crate::config::state_dir;
use crate::fsutil::{names, read_entries};
use crate::model::{ActionKind, Item, RiskLevel, RuleKind, Tier};
use crate::procs::{self, Proc};
use crate::providers::git;
use crate::util::{expand, home, iso8601, now, run_capture, tilde};
use serde::Serialize;
use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct CleanOptions {
    pub dry_run: bool,
    /// Move to the Trash instead of deleting (filesystem items only).
    pub trash: bool,
    /// Highest tier allowed (plans and agent autonomy). Risk mode still applies.
    pub max_tier: Option<Tier>,
    /// safe: only risk-free items. in-use: also recent, agent working, dirty worktrees
    /// (stashed first), check-first. dangerous: also running builds, data, protected,
    /// system paths, unreachable commits.
    pub mode: RiskLevel,
    /// Who asked: cli, app, mcp, schedule:<id>.
    pub actor: String,
    pub backup: crate::config::BackupConfig,
    /// Erase moved folders in a detached `poo gc` so the clean returns quickly.
    pub background_delete: bool,
    /// The user's `[safety]` lists, checked again here: the report may predate them.
    pub safety: std::sync::Arc<crate::safety::Safety>,
    /// Nobody picked these items (an agent without the user's approval): check-first
    /// items are refused, as they are for schedules and hooks.
    pub unattended: bool,
    /// `scan.hot_minutes`: a worktree with git activity this recent is in use.
    pub hot_minutes: u64,
}

impl Default for CleanOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            trash: false,
            max_tier: None,
            mode: RiskLevel::Standard,
            actor: "cli".into(),
            backup: Default::default(),
            background_delete: false,
            safety: Default::default(),
            unattended: false,
            hot_minutes: 60,
        }
    }
}

impl CleanOptions {
    /// Options for a caller, with the user's backup settings applied.
    pub fn from_config(cfg: &crate::config::Config, mode: RiskLevel, dry_run: bool, actor: &str) -> Self {
        Self {
            dry_run,
            trash: cfg.backup.use_trash,
            max_tier: Some(Tier::Warm),
            mode,
            actor: actor.into(),
            backup: cfg.backup.clone(),
            background_delete: true,
            safety: std::sync::Arc::new(crate::safety::Safety::new(&cfg.safety)),
            unattended: false,
            hot_minutes: cfg.scan.hot_minutes as u64,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ItemResult {
    pub id: String,
    pub path: String,
    pub name: String,
    /// cleaned | skipped | failed | would-clean
    pub status: String,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Risks accepted for this item (force or danger mode).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// What poo did to keep things recoverable (stash refs, backups, rescue branches).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// Set by SIGTERM/SIGINT: finish the item in flight, then stop.
pub static CANCEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    CANCEL.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Lets a running clean stop between items when the app presses Cancel or you hit ^C.
pub fn install_cancel_handler() {
    unsafe {
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CleanProgress {
    pub event: &'static str,
    pub done: usize,
    pub total: usize,
    pub freed_bytes: u64,
    pub total_bytes: u64,
    pub current: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CleanResult {
    pub cancelled: bool,
    /// Deleted folders were moved aside; a background `poo gc` erases them.
    pub background_delete: bool,
    /// Of `freed_bytes`, what the background erase is still working through: free space
    /// catches up when it finishes (seconds for most cleans).
    pub erasing_bytes: u64,
    pub dry_run: bool,
    pub mode: RiskLevel,
    pub freed_bytes: u64,
    pub cleaned: usize,
    pub skipped: usize,
    pub failed: usize,
    pub disk_free_before: u64,
    pub disk_free_after: u64,
    pub results: Vec<ItemResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_note: Option<String>,
    /// Set when POO_READ_ONLY forced this run to a dry run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_only: Option<String>,
}

/// Testing and demo aid: with `POO_READ_ONLY=1` every clean, free, schedule run and hook
/// action is a dry run. It only adds safety; nothing turns it off from config or a mod.
pub fn read_only() -> bool {
    std::env::var("POO_READ_ONLY").map_or(false, |v| !v.is_empty() && v != "0")
}

pub const READ_ONLY_NOTE: &str = "POO_READ_ONLY is set: this was a dry run, nothing was deleted or changed";

/// Testing and demo aid: with `POO_CLEAN_ONLY_UNDER=<dir>` the floor refuses every path
/// outside that folder (and every virtual item). A folder that does not resolve refuses all.
pub fn clean_only_under() -> Option<Result<PathBuf, String>> {
    let v = std::env::var_os("POO_CLEAN_ONLY_UNDER").filter(|v| !v.is_empty())?;
    Some(std::fs::canonicalize(&v).map_err(|_| format!("POO_CLEAN_ONLY_UNDER `{}` does not exist; refusing everything", PathBuf::from(&v).display())))
}

/// Never touched, in any mode.
pub const NEVER: &[&str] = &[
    ".ssh", ".gnupg", "Keychains", "Mobile Documents", ".password-store", ".aws", ".kube",
    "1Password", "com.apple.TCC", "Photos Library.photoslibrary", "Mail", "CloudStorage",
    // A connected device's filesystem, mounted under ~/Library/Developer/CoreDevice.
    "DeviceFS",
];

/// System paths danger mode still refuses.
const CRITICAL: &[&str] = &[
    "/", "/System", "/bin", "/sbin", "/usr", "/etc", "/private/etc", "/var", "/private/var",
    "/Library", "/Applications", "/Users", "/Volumes", "/opt", "/opt/homebrew", "/cores", "/dev",
    "/private", "/private/var/db", "/Library/Apple", "/Library/Keychains", "/nix", "/usr/local",
];

/// Whole trees danger mode never enters.
const CRITICAL_TREES: &[&str] = &[
    "/System", "/bin", "/sbin", "/etc", "/private/etc", "/dev", "/Library/Apple", "/Library/Keychains",
    "/private/var/db", "/private/var/root", "/Library/Extensions", "/Library/Frameworks", "/Library/LaunchDaemons",
    "/Library/LaunchAgents", "/Library/PrivilegedHelperTools", "/Applications/Utilities",
    // Installed software; /usr/local stays open below these for caches and the like.
    "/usr/local/bin", "/usr/local/sbin", "/usr/local/lib", "/usr/local/include", "/usr/local/etc",
    "/usr/local/share",
];

/// Trees under your home that poo never enters or deletes from, in any mode. OrbStack mounts
/// container and VM filesystems at ~/OrbStack; their space lives in its disk image.
const NEVER_HOME_TREES: &[&str] = &["OrbStack"];

/// Symlinks macOS itself puts at the top of the disk; an ancestor through one of these is fine.
const SYSTEM_LINKS: &[&str] = &["/var", "/tmp", "/etc"];

/// The first folder above `p` that is a symlink, other than macOS's own /var, /tmp and /etc.
pub fn symlinked_ancestor(p: &Path) -> Option<PathBuf> {
    let mut cur = PathBuf::new();
    for c in p.parent()?.components() {
        cur.push(c);
        if SYSTEM_LINKS.iter().any(|s| Path::new(s) == cur) {
            continue;
        }
        if std::fs::symlink_metadata(&cur).map_or(false, |m| m.file_type().is_symlink()) {
            return Some(cur);
        }
    }
    None
}

/// The app bundle `p` sits inside (not `p` itself when it is the bundle).
pub fn enclosing_app_bundle(p: &Path) -> Option<PathBuf> {
    let mut cur = PathBuf::new();
    let parent = p.parent()?;
    for c in parent.components() {
        cur.push(c);
        if c.as_os_str().to_string_lossy().to_lowercase().ends_with(".app") {
            return Some(cur);
        }
    }
    None
}

/// The one way into an app bundle: a `versions` rule whose folder of versions lives inside
/// one (browser framework versions), deleting a direct child of that folder. The provider
/// itself always keeps the current version.
fn bundle_exception(item: &Item, rule: Option<&crate::catalog::Rule>) -> bool {
    let Some(rule) = rule else { return false };
    if rule.kind != RuleKind::Provider || rule.provider.as_deref() != Some("versions") {
        return false;
    }
    let Some(dir) = rule.param_str("path").map(|d| expand(&d)) else { return false };
    let dir = std::fs::canonicalize(&dir).unwrap_or(dir);
    let p = Path::new(&item.path);
    let parent = p.parent().and_then(|d| std::fs::canonicalize(d).ok());
    parent.as_deref() == Some(dir.as_path()) && p.file_name().map_or(false, |n| n != "Current")
}

/// Local snapshots are someone's backups: the only snapshot command poo runs is
/// `tmutil deletelocalsnapshots <date>` for one Time Machine snapshot older than a day.
fn snapshot_command_check(item: &Item) -> Result<(), String> {
    let Some(cmd) = &item.action.command else { return Ok(()) };
    let bin = cmd.first().map(|b| Path::new(b).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default());
    let touches = |words: &[&str]| cmd.iter().any(|a| words.contains(&a.as_str()));
    match bin.as_deref() {
        Some("tmutil") => {
            if !touches(&["deletelocalsnapshots"]) {
                return if touches(&["thinlocalsnapshots", "delete", "disable", "disablelocal", "removedestination"]) {
                    Err("poo only removes single Time Machine snapshots older than a day".into())
                } else {
                    Ok(())
                };
            }
            let date = match cmd.as_slice() {
                [_, sub, date] if sub == "deletelocalsnapshots" => date,
                _ => return Err("poo removes one Time Machine snapshot at a time, by date".into()),
            };
            let at = crate::providers::snapshots::parse_snapshot_date(date)
                .ok_or_else(|| format!("`{}` is not a snapshot date", date))?;
            if now() - at < 24 * 3600 {
                return Err("this Time Machine snapshot is less than a day old; poo leaves it".into());
            }
            Ok(())
        }
        Some("diskutil") if touches(&["deleteSnapshot", "deletesnapshot"]) => {
            Err("poo does not delete APFS snapshots made by other apps; use the app that made them".into())
        }
        _ => Ok(()),
    }
}

/// Why poo will not clean a report-only item, and where to manage it instead.
pub fn report_only_message(item: &Item) -> String {
    match &item.recommend {
        Some(r) => format!("report only: poo shows this but does not clean it. {}", r),
        None => "report only: poo shows this but does not clean it".to_string(),
    }
}

/// The floor. In danger mode a few checks loosen; the rest always hold.
pub fn floor_check(item: &Item, rule_kind: Option<RuleKind>, rule_system: bool, mode: RiskLevel) -> Result<Vec<String>, String> {
    floor_check_inner(item, rule_kind, rule_system, false, mode)
}

/// The floor for an item and the rule that found it (what `clean` uses).
pub fn floor_check_rule(item: &Item, rule: Option<&crate::catalog::Rule>, mode: RiskLevel) -> Result<Vec<String>, String> {
    floor_check_inner(item, rule.map(|r| r.kind), rule.map_or(false, |r| r.system), bundle_exception(item, rule), mode)
}

fn floor_check_inner(item: &Item, rule_kind: Option<RuleKind>, rule_system: bool, in_bundle_ok: bool, mode: RiskLevel) -> Result<Vec<String>, String> {
    let mut warnings = vec![];
    let only_under = clean_only_under().transpose()?;
    if only_under.is_some() && item.path.contains("://") {
        return Err("POO_CLEAN_ONLY_UNDER is set: virtual items are refused".into());
    }
    if item.action.kind == ActionKind::Command {
        snapshot_command_check(item)?;
    }
    if item.path.contains("://") {
        return match item.action.kind {
            ActionKind::Command => Ok(warnings),
            _ => Err("virtual items can only be cleaned by a command".into()),
        };
    }
    let raw = PathBuf::from(&item.path);
    if !raw.is_absolute() {
        return Err("path is not absolute".into());
    }
    if raw.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err("path contains `..`".into());
    }
    // A symlinked folder above the item could point anywhere; only macOS's own links pass.
    if let Some(link) = symlinked_ancestor(&raw) {
        return Err(format!("a folder above it is a symlink ({})", link.display()));
    }
    // Resolve symlinked parents (/var -> /private/var) but never the item itself.
    let p = match (raw.parent().and_then(|d| std::fs::canonicalize(d).ok()), raw.file_name()) {
        (Some(dir), Some(name)) => dir.join(name),
        _ => raw.clone(),
    };
    if let Some(root) = &only_under {
        if !p.starts_with(root) || &p == root {
            return Err(format!("outside POO_CLEAN_ONLY_UNDER ({})", root.display()));
        }
    }
    let h = home();
    let tmp = std::env::var("TMPDIR").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("/tmp"));
    let tmp = std::fs::canonicalize(&tmp).unwrap_or(tmp);
    // macOS volumes ignore letter case, and canonicalize keeps the case it was given: every
    // refusal compares lowercased (`keychains` is `Keychains`); what allows compares exactly.
    let lower = |x: &Path| PathBuf::from(x.to_string_lossy().to_lowercase());
    let (pl, hl) = (lower(&p), lower(&h));
    if p == h || h.starts_with(&p) || pl == hl || hl.starts_with(&pl) {
        return Err("that is your home folder or one of its parents".into());
    }
    let inside_home = p.starts_with(&h);
    let user_cache = crate::util::darwin_user_cache_dir().and_then(|c| std::fs::canonicalize(c).ok());
    let inside_tmp = (p.starts_with(&tmp) && p != tmp) || user_cache.as_ref().map_or(false, |c| p.starts_with(c) && &p != c);
    if !(inside_home || inside_tmp || rule_system) {
        if mode < RiskLevel::Danger {
            return Err("outside your home and temp folders (needs --dangerously-include-protected)".into());
        }
        let ps = p.to_string_lossy();
        let under_usr = pl.starts_with("/usr") && !pl.starts_with("/usr/local");
        if CRITICAL.iter().any(|c| pl == lower(Path::new(c)))
            || CRITICAL_TREES.iter().any(|c| pl.starts_with(lower(Path::new(c))))
            || under_usr
            || p.components().count() < 3
        {
            return Err("a system folder poo never deletes".into());
        }
        warnings.push(format!("outside your home folder: {}", ps));
    }
    if inside_home || pl.starts_with(&hl) {
        let depth = pl.strip_prefix(&hl).map(|r| r.components().count()).unwrap_or(0);
        if depth < 2 {
            return Err("too close to your home folder".into());
        }
    }
    for t in NEVER_HOME_TREES {
        let tree = h.join(t).to_string_lossy().to_lowercase();
        let ps = p.to_string_lossy().to_lowercase();
        if ps == tree || ps.starts_with(&format!("{}/", tree)) {
            return Err(format!("inside ~/{}, which poo never touches", t));
        }
    }
    if let Some(app) = enclosing_app_bundle(&p) {
        if !in_bundle_ok {
            return Err(format!("inside the app bundle {}; poo never changes app bundles", app.display()));
        }
    }
    for c in p.components() {
        let s = c.as_os_str().to_string_lossy();
        if NEVER.iter().any(|n| n.eq_ignore_ascii_case(&s)) {
            return Err(format!("path goes through protected `{}`", s));
        }
        if s.to_lowercase().starts_with(".env") {
            return Err("looks like an env file".into());
        }
    }
    let md = std::fs::symlink_metadata(&p).map_err(|_| "no longer exists".to_string())?;
    if md.file_type().is_symlink() {
        return Err("is a symlink".into());
    }
    if rule_kind == Some(RuleKind::Artifact) && md.is_dir() && p.join(".git").exists() {
        if mode < RiskLevel::Danger {
            return Err("contains a .git entry (needs --dangerously-include-protected)".into());
        }
        warnings.push("contains a .git entry".into());
    }
    if item.action.kind == ActionKind::WorktreeRemove && !p.join(".git").is_file() {
        return Err("is not a linked git worktree".into());
    }
    Ok(warnings)
}

/// Re-checks that an artifact still looks like what its rule describes.
fn still_matches(item: &Item, cat: &Catalog) -> Result<(), String> {
    let Some(rule) = cat.rule(&item.rule) else {
        return Err(format!("rule `{}` no longer exists", item.rule));
    };
    if !rule.enabled {
        return Err(format!("rule `{}` is disabled", item.rule));
    }
    if rule.kind == RuleKind::Artifact {
        let p = Path::new(&item.path);
        let parent = p.parent().ok_or("no parent")?;
        let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let parent_names = names(&read_entries(parent));
        let child_names = names(&read_entries(p));
        if !rule.matches_artifact(&name, p, &parent_names, &child_names) {
            return Err("no longer matches its rule".into());
        }
        if rule.ignored {
            let ok = std::process::Command::new("git")
                .args(["--no-optional-locks", "-C", &parent.to_string_lossy(), "check-ignore", "-q", &item.path])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !ok {
                return Err("git no longer ignores it".into());
            }
        }
    }
    Ok(())
}

/// An exec guard that has not answered by then counts as "could not tell".
const GUARD_TIMEOUT_SECS: u64 = 30;

/// Guards veto cleaning. In danger mode they warn instead.
fn run_guards(item: &Item, cat: &Catalog, procs_list: &[Proc]) -> Result<(), String> {
    let project = item.project.clone().unwrap_or_else(|| item.path.clone());
    let scope = Path::new(&project);
    let path = Path::new(&item.path);
    // Running builds: always checked, whatever guards mods or config disable. A build in this
    // project keeps what it may be using (see procs::build_touches); one anywhere else keeps
    // what it runs in or names.
    let rule = cat.rule(&item.rule);
    let build = procs_list.iter().find(|p| {
        procs::is_build_tool(&p.tool, &cat.build_tools) && cat.build_touches(p, path, rule, p.works_in(scope).then_some(scope))
    });
    if let Some(p) = build {
        return Err(format!("{} (pid {}) is building in {}", p.tool, p.pid, tilde(scope)));
    }
    for g in &cat.guards {
        match g.kind.as_str() {
            "process" => {
                // A guard's own names keep the whole project.
                let hit = procs_list.iter().find(|p| p.works_in(scope) && (g.names.contains(&p.name) || g.names.contains(&p.tool)));
                if let Some(p) = hit {
                    return Err(format!("{} (pid {}) is running in {}", p.tool, p.pid, tilde(scope)));
                }
            }
            "file-nonempty" => {
                let Some(f) = &g.file else { continue };
                let path = expand(&f.replace("{project}", &project).replace("{path}", &item.path));
                if std::fs::metadata(&path).map(|m| m.len() > 0).unwrap_or(false) {
                    return Err(format!("guard `{}`: {} is not empty", g.id, tilde(&path)));
                }
            }
            "exec" => {
                let Some(cmd) = &g.command else { continue };
                let mut argv = cmd.clone();
                if let Some(d) = &g.mod_dir {
                    let f = d.join(&argv[0]);
                    if f.exists() {
                        argv[0] = f.to_string_lossy().to_string();
                    }
                }
                let json = serde_json::to_string(item).unwrap_or_default();
                // Three answers: yes cleans, no blocks, and "could not tell" blocks too.
                match crate::util::run_probe(&argv, Some(json.as_bytes()), GUARD_TIMEOUT_SECS) {
                    crate::util::Probe::Yes => {}
                    crate::util::Probe::No(msg) => {
                        return Err(format!("guard `{}`: {}", g.id, if msg.is_empty() { "blocked".into() } else { msg }));
                    }
                    crate::util::Probe::Unknown(why) => {
                        return Err(format!("guard `{}` could not tell ({}); skipped to be safe", g.id, why));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Deletes `p` (or, with `contents_only`, everything in it). Folders are renamed into the
/// graveyard in one step and erased by a detached reaper (`background`) or right away; a
/// folder that cannot be renamed there (another volume) is erased in place, in parallel.
/// Returns whether erasing continues in the background.
fn delete_path(p: &Path, contents_only: bool, background: bool, bytes: u64) -> Result<bool, String> {
    let md = match std::fs::symlink_metadata(p) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(GONE.into()),
        Err(e) => return Err(e.to_string()),
    };
    if contents_only {
        // One graveyard entry holds all the children; a child that cannot move is erased in place.
        let mut staging = crate::delete::Staging::grave(p, Some(bytes)).ok();
        let mut errors = vec![];
        for e in read_entries(p) {
            if staging.as_mut().is_none_or(|s| s.take(&e.path).is_err()) {
                if let Err(err) = crate::delete::erase(&e.path, false) {
                    errors.push(err);
                }
            }
        }
        let buried = match staging {
            Some(s) if !s.is_empty() => s.commit(None).ok(),
            Some(s) => {
                let _ = s.undo();
                None
            }
            None => None,
        };
        let background = finish_burial(buried, background, &mut errors);
        return match errors.first() {
            None => Ok(background),
            Some(e) => Err(e.clone()),
        };
    }
    if !md.is_dir() {
        return std::fs::remove_file(p).map(|_| false).map_err(|e| e.to_string());
    }
    match crate::delete::bury(p, Some(bytes)) {
        Ok(grave) => {
            let mut errors = vec![];
            let background = finish_burial(Some(grave), background, &mut errors);
            match errors.pop() {
                None => Ok(background),
                Some(e) => Err(format!("moved to the graveyard but erasing failed: {}", e)),
            }
        }
        // Gone between the check and the move: not something this clean freed.
        Err(_) if std::fs::symlink_metadata(p).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound) => Err(GONE.into()),
        Err(_) => crate::delete::erase(p, false).map(|_| false),
    }
}

/// Erases a graveyard entry now unless a background reaper will. Returns whether it will.
fn finish_burial(grave: Option<PathBuf>, background: bool, errors: &mut Vec<String>) -> bool {
    match grave {
        Some(_) if background => true,
        Some(g) => {
            if let Err(e) = crate::delete::erase(&g, false) {
                errors.push(e);
            }
            false
        }
        None => false,
    }
}

/// Set as the error when an item vanished between poo's check and the delete: another clean
/// or the tool that owns it got there first. Reported as skipped, not failed.
pub const GONE: &str = "already gone: something else removed it after poo checked (another clean, or the tool that owns it)";

/// The Trash for `p`: ~/.Trash on the home volume, the volume's own .Trashes/<uid> elsewhere
/// (a rename cannot cross volumes).
fn trash_dir_for(p: &Path) -> PathBuf {
    use std::os::unix::fs::MetadataExt;
    let dev = |x: &Path| std::fs::symlink_metadata(x).ok().map(|m| m.dev());
    let pd = dev(p);
    if pd.is_none() || pd == dev(&home()) {
        return home().join(".Trash");
    }
    let mut root = p;
    while let Some(parent) = root.parent() {
        if dev(parent) != pd {
            break;
        }
        root = parent;
    }
    root.join(".Trashes").join(unsafe { libc::getuid() }.to_string())
}

fn trash_path(p: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(p) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(GONE.into()),
        _ => {}
    }
    let trash = trash_dir_for(p);
    let _ = std::fs::create_dir_all(&trash);
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "item".into());
    let mut target = trash.join(&name);
    let mut n = 1;
    while target.exists() {
        target = trash.join(format!("{} {}", name, n));
        n += 1;
    }
    std::fs::rename(p, &target).map_err(|e| format!("could not move to Trash: {}", e))
}

/// Erases what earlier cleans left in the graveyard, waiting for a reaper already at it.
pub fn empty_graveyard() -> u64 {
    if read_only() {
        return 0;
    }
    crate::delete::reap().freed
}

fn git_out(dir: &str, args: &[impl AsRef<OsStr>]) -> Result<String, String> {
    let out = std::process::Command::new("git").arg("-C").arg(dir).args(args).output().map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

fn copy_ignored_files(wt: &Path, dest: &Path, files: &[PathBuf], max_total: u64) -> Result<u64, String> {
    let mut total = 0;
    for file in files {
        let from = wt.join(file);
        let metadata = std::fs::symlink_metadata(&from).map_err(|e| e.to_string())?;
        if !metadata.is_file() {
            return Err("an ignored file changed type during backup".into());
        }
        if metadata.len() > max_total - total {
            return Err("ignored files exceed the configured backup size limit".into());
        }
        let to = dest.join(file);
        std::fs::create_dir_all(to.parent().unwrap()).map_err(|e| e.to_string())?;
        let copied = std::fs::copy(&from, &to).map_err(|e| e.to_string())?;
        if copied > max_total - total {
            return Err("ignored files exceed the configured backup size limit".into());
        }
        total += copied;
    }
    Ok(total)
}

#[cfg(test)]
#[test]
fn ignored_file_backup_reports_copy_and_size_errors() {
    let root = std::env::temp_dir().join(format!("poo-ignored-backup-{}", std::process::id()));
    let source = root.join("source");
    let dest = root.join("backup");
    let file = PathBuf::from("settings");
    std::fs::create_dir_all(&source).unwrap();
    std::fs::create_dir_all(dest.join(&file)).unwrap();
    std::fs::write(source.join(&file), b"test").unwrap();
    let files = [file];

    let copy_error = copy_ignored_files(&source, &dest, &files, 4);
    std::fs::remove_dir(dest.join(&files[0])).unwrap();
    let size_error = copy_ignored_files(&source, &dest, &files, 3);
    let copied = copy_ignored_files(&source, &dest, &files, 4);
    let contents = std::fs::read(dest.join(&files[0])).unwrap();
    std::fs::remove_dir_all(root).unwrap();

    assert!(copy_error.is_err());
    assert!(size_error.unwrap_err().contains("backup size limit"));
    assert_eq!(copied.unwrap(), 4);
    assert_eq!(contents, b"test");
}

/// Build output poo found inside a worktree: not work, and not worth looking through.
fn worktree_artifacts(item: &Item) -> Vec<PathBuf> {
    item.meta
        .get("artifacts")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(PathBuf::from)).collect())
        .unwrap_or_default()
}

/// Ignored entries of the worktree at `wt` that removing it erases and nothing keeps a copy
/// of: folders no artifact rule explains (run output, notes, data) and files too big for the
/// config-file backup. Known build output (`artifacts`), symlinks, and folders holding only
/// those or nested checkouts (judged by `git::nested_checkouts`) do not count. Relative to
/// `wt`; a folder is listed once, not again for what is inside it.
pub fn unbacked_ignored(wt: &Path, listing: &[u8], artifacts: &[PathBuf], cat: &Catalog, max_file_bytes: u64) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = vec![];
    for entry in listing.split(|&b| b == 0).filter(|s| !s.is_empty()) {
        let rel = PathBuf::from(OsStr::from_bytes(entry.strip_suffix(b"/").unwrap_or(entry)));
        let abs = wt.join(&rel);
        if artifacts.iter().any(|a| abs.starts_with(a)) || out.iter().any(|o| rel.starts_with(o)) {
            continue;
        }
        let Ok(md) = std::fs::symlink_metadata(&abs) else { continue };
        let unbacked = if md.is_dir() {
            holds_files(&abs, artifacts) && !explained_artifact(&abs, cat)
        } else {
            md.is_file() && md.len() > max_file_bytes
        };
        if unbacked {
            out.push(rel);
        }
    }
    out
}

/// What the user reads: "runs, notes, save.sav and 2 more".
pub fn describe_unbacked(paths: &[PathBuf]) -> String {
    const SHOWN: usize = 3;
    let names: Vec<String> = paths.iter().take(SHOWN).map(|p| p.display().to_string()).collect();
    match paths.len().saturating_sub(SHOWN) {
        0 => names.join(", "),
        more => format!("{} and {} more", names.join(", "), more),
    }
}

/// Whether an ignored folder is build output an artifact rule recognizes, judged the way the
/// scan's walk does.
fn explained_artifact(dir: &Path, cat: &Catalog) -> bool {
    let (Some(name), Some(parent)) = (dir.file_name(), dir.parent()) else { return false };
    let name = name.to_string_lossy();
    let parent = names(&crate::fsutil::read_entries_lite(parent));
    let children = names(&crate::fsutil::read_entries_lite(dir));
    cat.enabled_rules().any(|r| r.matches_artifact(&name, dir, &parent, &children))
}

/// How many folders `holds_files` looks through before it assumes the worst.
const HOLDS_WALK_LIMIT: usize = 10_000;

/// Whether `dir` holds a file outside nested checkouts and the folders in `skip`. Never
/// follows symlinks; a folder it cannot read, or too many folders, count as holding files.
fn holds_files(dir: &Path, skip: &[PathBuf]) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    let mut seen = 0usize;
    while let Some(d) = stack.pop() {
        seen += 1;
        if seen > HOLDS_WALK_LIMIT {
            return true;
        }
        let Ok(rd) = std::fs::read_dir(&d) else { return true };
        let entries: Vec<_> = rd.flatten().collect();
        if entries.iter().any(|e| e.file_name() == ".git") {
            continue;
        }
        for e in entries {
            match e.file_type() {
                Ok(t) if t.is_dir() => {
                    let p = e.path();
                    if !skip.contains(&p) {
                        stack.push(p);
                    }
                }
                Ok(t) if t.is_symlink() => {}
                _ => return true,
            }
        }
    }
    false
}

/// The worktree's HEAD when it is detached at commits no branch or remote branch has, asked
/// now: commits made after the scan are not in the report.
fn unreachable_head(item: &Item) -> Result<Option<String>, String> {
    let repo = item.repo.as_deref().ok_or("worktree has no repo")?;
    if git_out(&item.path, &["symbolic-ref", "-q", "HEAD"]).is_ok() {
        return Ok(None);
    }
    let head = git_out(&item.path, &["rev-parse", "--verify", "HEAD"]).map_err(|e| format!("could not read HEAD: {}", e))?;
    Ok((!git::reachable(Path::new(repo), &head)).then_some(head))
}

/// What a worktree holds now that removing it would lose for good, whatever the report said:
/// checkouts inside it (a clone in vendor/, an agent's worktree, a submodule) and ignored
/// files no rule explains go with it, and poo cannot stash or rescue them. Refused below
/// danger mode; warnings in it.
fn worktree_admit(item: &Item, cat: &Catalog, opts: &CleanOptions, procs_list: &[Proc]) -> Result<Vec<String>, String> {
    let mode = opts.mode;
    let mut warnings = vec![];
    // In use since the scan: an agent, editor or shell opened in it, or a commit, checkout
    // or rebase in the last scan.hot_minutes. Same level as the scan's risks.
    let wt = Path::new(&item.path);
    let present = procs::presence_inside(procs_list, wt);
    if !present.is_empty() {
        let e = format!("{} is open here; cleaning costs it a rebuild", present.join(", "));
        if mode < RiskLevel::Force {
            return Err(format!("{} (needs --include-in-use)", e));
        }
        warnings.push(format!("agent-active: {}", e));
    }
    let hot_secs = opts.hot_minutes as i64 * 60;
    if let Some(t) = git::last_activity(wt).filter(|t| now() - t < hot_secs) {
        let e = format!("git activity here {}", crate::util::age(t));
        if mode < RiskLevel::Force {
            return Err(format!("{} (needs --include-in-use)", e));
        }
        warnings.push(format!("recent: {}", e));
    }
    // With rescue branches on, the removal itself asks (right before it removes) and saves them.
    if !opts.backup.rescue_branches && unreachable_head(item)?.is_some() {
        if mode < RiskLevel::Danger {
            return Err("detached commits on no branch, and backup.rescue_branches is off (needs --dangerously-include-protected, which loses them)".into());
        }
        warnings.push("unreachable-commits: detached commits on no branch are lost (dangling until git gc)".into());
    }
    let artifacts = worktree_artifacts(item);
    match git::nested_checkouts(Path::new(&item.path), &artifacts) {
        Ok(nested) => {
            for n in nested.iter().filter(|n| n.loses.is_some()) {
                if mode < RiskLevel::Danger {
                    return Err(format!("contains {} (needs --dangerously-include-protected, which erases it)", n.describe()));
                }
                warnings.push(format!("nested-checkout: erases {}", n.describe()));
            }
        }
        Err(e) if mode < RiskLevel::Danger => {
            return Err(format!("could not check for checkouts inside it ({}) (needs --dangerously-include-protected)", e));
        }
        Err(e) => warnings.push(format!("nested-checkout: could not check for checkouts inside it ({})", e)),
    }
    // Ignored folders no rule explains and big ignored files: no stash or backup takes them.
    match git::ignored_listing(wt).map(|l| unbacked_ignored(wt, &l, &artifacts, cat, opts.backup.max_file_bytes)) {
        Some(u) if u.is_empty() => {}
        Some(u) => {
            let e = format!("ignored files no rule explains and no backup covers: {}", describe_unbacked(&u));
            if mode < RiskLevel::Danger {
                return Err(format!("holds {} (needs --dangerously-include-protected, which erases them)", e));
            }
            warnings.push(format!("ignored-data: erases {}", e));
        }
        None if mode < RiskLevel::Danger => {
            return Err("could not list its ignored files (needs --dangerously-include-protected)".into());
        }
        None => warnings.push("ignored-data: could not list its ignored files".into()),
    }
    Ok(warnings)
}

/// Removes a linked worktree while keeping everything recoverable. Returns whether part of it
/// is still being erased in the background.
fn remove_worktree(item: &Item, opts: &CleanOptions, notes: &mut Vec<String>) -> Result<bool, String> {
    let mode = opts.mode;
    let cfgb = &opts.backup;
    let repo = item.repo.clone().ok_or("worktree has no repo")?;
    let wt = Path::new(&item.path);
    let label = wt.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "worktree".into());
    let label = if label == Path::new(&repo).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default() {
        // ~/.codex/worktrees/<task>/<repo>: the task folder names it.
        wt.parent().and_then(|p| p.file_name()).map(|n| format!("{}-{}", n.to_string_lossy(), label)).unwrap_or(label)
    } else {
        label
    };
    // What git ignores here, read once: the backup takes its small files, step 4 its folders.
    let ignored = git::ignored_listing(wt);
    // 1. Copy small ignored files (.env, Local.xcconfig...) that removal would delete.
    if cfgb.config_files {
        let listing = ignored.as_deref().ok_or("could not list ignored files for backup")?;
        let small = git::small_ignored_files_in(wt, listing, cfgb.max_file_bytes)?;
        if !small.is_empty() {
            let dest = crate::backup::new_folder(&label).map_err(|e| format!("could not create worktree backup: {}", e))?;
            let total = copy_ignored_files(wt, &dest, &small, cfgb.max_total_bytes).map_err(|e| {
                let _ = std::fs::remove_dir_all(&dest);
                format!("could not back up ignored files: {}", e)
            })?;
            let copied = small.len() as u64;
            let b = crate::backup::record(crate::backup::Backup {
                id: String::new(),
                at: now(),
                kind: "files".into(),
                label: label.clone(),
                source: item.path.clone(),
                item: Some(item.id.clone()),
                path: Some(dest.to_string_lossy().to_string()),
                repo: Some(repo.clone()),
                r#ref: None,
                files: copied,
                bytes: total,
                exists: true,
            })
            .map_err(|e| format!("could not record worktree backup: {}", e))?;
            notes.push(format!("backed up {} to {} (backup {})", crate::util::plural(copied, "ignored config file"), tilde(&dest), b.id));
        }
    }
    let has = |tag: &str| item.risks.iter().any(|r| r.tag == tag);
    // 2. Re-check uncommitted work now. Build output poo knows about does not count.
    let artifacts = worktree_artifacts(item);
    let dirty = git::dirty_state(wt, &artifacts).ok_or("could not read git status")?;
    if dirty.is_dirty() {
        if mode < RiskLevel::Force {
            return Err(format!("has uncommitted work ({}); needs --include-in-use, which stashes it first", dirty.summary()));
        }
        if cfgb.stash_dirty {
            // Stash only the real work, never untracked build output, into the stash every
            // checkout of the repo shares.
            let msg = format!("poo: {} {}", label, iso8601(now()));
            let mut args: Vec<OsString> = vec![
                "--literal-pathspecs".into(), "stash".into(), "push".into(), "--include-untracked".into(),
                "-m".into(), msg.clone().into(), "--".into(),
            ];
            args.extend(dirty.modified.iter().cloned());
            args.extend(dirty.untracked.iter().cloned());
            git_out(&item.path, &args)?;
            let again = git::dirty_state(wt, &artifacts).ok_or("could not read git status after stashing")?;
            if again.is_dirty() {
                return Err(format!("stashed, but work remains ({}); left the worktree in place", again.summary()));
            }
            let b = crate::backup::record(crate::backup::Backup {
                id: String::new(),
                at: now(),
                kind: "stash".into(),
                label: label.clone(),
                source: item.path.clone(),
                item: Some(item.id.clone()),
                path: None,
                repo: Some(repo.clone()),
                r#ref: Some(msg.clone()),
                files: (dirty.modified.len() + dirty.untracked.len()) as u64,
                bytes: 0,
                exists: true,
            }).map_err(|e| format!("could not record worktree stash: {}", e))?;
            notes.push(format!("stashed uncommitted work as \"{}\" in {} (backup {})", msg, tilde(Path::new(&repo)), b.id));
        } else if mode < RiskLevel::Danger {
            return Err("has uncommitted work and backup.stash_dirty is off; needs --dangerously-include-protected, which discards it".into());
        } else {
            notes.push(format!("discarded uncommitted work ({}) because backup.stash_dirty is off", dirty.summary()));
        }
    }
    // 3. Detached commits on no branch get a rescue branch. Asked now, not from the report:
    // commits made after the scan count too.
    if let Some(head) = unreachable_head(item)? {
        if cfgb.rescue_branches {
            let branch = format!("poo/{}-{}", label, now());
            git_out(&repo, &["branch", &branch, &head])?;
            let b = crate::backup::record(crate::backup::Backup {
                id: String::new(),
                at: now(),
                kind: "branch".into(),
                label: label.clone(),
                source: item.path.clone(),
                item: Some(item.id.clone()),
                path: None,
                repo: Some(repo.clone()),
                r#ref: Some(branch.clone()),
                files: 0,
                bytes: 0,
                exists: true,
            }).map_err(|e| format!("could not record worktree rescue branch: {}", e))?;
            notes.push(format!("kept detached commits on branch {} (backup {})", branch, b.id));
        } else if mode < RiskLevel::Danger {
            return Err("detached commits on no branch, and backup.rescue_branches is off; needs --dangerously-include-protected, which loses them".into());
        } else {
            notes.push(format!(
                "detached commits at {} are lost because backup.rescue_branches is off (dangling until git gc)",
                &head[..head.len().min(12)]
            ));
        }
    }
    if has("locked") {
        let _ = git_out(&repo, &["worktree", "unlock", &item.path]);
    }
    // 4. Move ignored folders (node_modules, target, DerivedData) aside first, so git only
    // deletes the checked-in files one by one; if git refuses, they go back.
    let staged = stage_ignored(wt, ignored.as_deref());
    // 5. Remove. What is left is committed, stashed, ignored or known build output, so
    // --force only skips git's refusal over untracked build folders.
    if let Err(e) = git_out(&repo, &["worktree", "remove", "--force", &item.path]) {
        return match staged.map(|s| s.undo()) {
            Some(Err(stuck)) => Err(format!("{}; {}", e, stuck)),
            _ => Err(e),
        };
    }
    let Some(staged) = staged else { return Ok(false) };
    match staged.commit(None) {
        Ok(grave) => {
            let mut errors = vec![];
            let background = finish_burial(Some(grave), opts.background_delete, &mut errors);
            if let Some(e) = errors.pop() {
                notes.push(format!("removed the worktree; erasing its ignored folders failed: {}", e));
            }
            Ok(background)
        }
        Err(e) => {
            notes.push(format!("removed the worktree; its ignored folders wait in the graveyard staging area ({})", e));
            Ok(false)
        }
    }
}

/// Moves a worktree's ignored folders into a staging area on the same volume, so removing the
/// worktree leaves git only the checked-in files. Only real folders inside the worktree (no
/// symlink on the way, same volume) move; a folder that cannot move stays for git to delete.
fn stage_ignored(wt: &Path, listing: Option<&[u8]>) -> Option<crate::delete::Staging> {
    let dev = |p: &Path| std::fs::symlink_metadata(p).ok().map(|m| std::os::unix::fs::MetadataExt::dev(&m));
    let wt_dev = dev(wt)?;
    let dirs: Vec<PathBuf> = git::ignored_dirs_in(wt, listing?)
        .into_iter()
        .filter(|d| {
            let Ok(rel) = d.strip_prefix(wt) else { return false };
            if rel.as_os_str().is_empty() || rel.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
                return false;
            }
            // Every folder from the worktree down to it must be a real folder on the same volume.
            let mut cur = wt.to_path_buf();
            rel.components().all(|c| {
                cur.push(c);
                std::fs::symlink_metadata(&cur).is_ok_and(|m| m.is_dir() && !m.file_type().is_symlink()) && dev(&cur) == Some(wt_dev)
            })
        })
        .collect();
    if dirs.is_empty() {
        return None;
    }
    let mut staging = crate::delete::Staging::new(wt).ok()?;
    for d in &dirs {
        let _ = staging.take(d);
    }
    if staging.is_empty() {
        let _ = staging.undo();
        return None;
    }
    Some(staging)
}

/// Cleans one item. Returns the bytes measured as freed when the item says how to measure
/// (owner commands re-measure their folder, snapshots the free space), otherwise None.
fn perform(item: &Item, cat: &Catalog, opts: &CleanOptions, notes: &mut Vec<String>, erasing: &mut bool) -> Result<Option<u64>, String> {
    let p = Path::new(&item.path);
    match item.action.kind {
        ActionKind::None => Err("this item has no clean action".into()),
        ActionKind::Delete if opts.trash => trash_path(p).map(|_| None),
        ActionKind::Trash => trash_path(p).map(|_| None),
        ActionKind::Delete => {
            let contents = item.meta.get("contents").and_then(|v| v.as_bool()).unwrap_or(false);
            *erasing = delete_path(p, contents, opts.background_delete, item.total_bytes)?;
            Ok(None)
        }
        ActionKind::Command => {
            let argv = command_argv(item).ok_or("no command")?;
            let timeout = cat.rule(&item.rule).map_or(600, |r| r.timeout_secs);
            let before = measure(item);
            let probe = crate::util::run_probe(&argv, None, timeout);
            // A simulator runtime removed outside poo (Xcode, another clean) since the scan.
            if !matches!(probe, crate::util::Probe::Yes) {
                if let Some(id) = item.path.strip_prefix("simruntime://") {
                    if crate::providers::simulator_runtime_exists(id) == Some(false) {
                        return Err(GONE.into());
                    }
                }
            }
            match probe {
                crate::util::Probe::Yes => {}
                crate::util::Probe::No(msg) if msg.is_empty() => return Err(format!("`{}` failed", shown(&argv))),
                crate::util::Probe::No(msg) => return Err(format!("`{}` failed: {}", shown(&argv), msg)),
                crate::util::Probe::Unknown(why) => return Err(why),
            }
            let after = measure(item);
            let freed = match (item.meta.get("measure").and_then(|m| m.as_str()), before, after) {
                (Some("purgeable"), Some(b), Some(a)) => Some(a.saturating_sub(b)),
                (_, Some(b), Some(a)) => Some(b.saturating_sub(a)),
                _ => None,
            };
            if let Some(f) = freed {
                notes.push(format!("measured {} freed", crate::util::bytes(f)));
            }
            Ok(freed)
        }
        ActionKind::WorktreeRemove => {
            *erasing = remove_worktree(item, opts, notes)?;
            Ok(None)
        }
    }
}

/// The command an item runs, with {path}, {id} and {name} filled in. Never through a shell.
pub fn command_argv(item: &Item) -> Option<Vec<String>> {
    let cmd = item.action.command.clone()?;
    Some(
        cmd.iter()
            .map(|a| {
                a.replace("{path}", &item.path)
                    .replace("{id}", item.meta.get("udid").and_then(|v| v.as_str()).unwrap_or(&item.id))
                    .replace("{name}", &item.name)
            })
            .collect(),
    )
}

/// A command for messages: the tool's name, not its full path.
fn shown(argv: &[String]) -> String {
    let mut v = argv.to_vec();
    if let Some(first) = v.first_mut() {
        if let Some(n) = Path::new(first.as_str()).file_name() {
            *first = n.to_string_lossy().to_string();
        }
    }
    v.join(" ")
}

/// What an item's `measure` hint says to look at: its folder's size, or free disk space.
fn measure(item: &Item) -> Option<u64> {
    match item.meta.get("measure").and_then(|m| m.as_str())? {
        "path" => Some(
            crate::fsutil::SizeCtx::default()
                .size_path(Path::new(&item.path), &Default::default())
                .map_or(0, |s| s.0.bytes),
        ),
        "purgeable" => Some(crate::fsutil::disk_info(&home()).free),
        _ => None,
    }
}

/// The rule's probe must say yes before its command runs. Three answers: yes runs, no and
/// "could not tell" (error, timeout, tool missing) both skip, with the reason.
pub fn probe_ok(item: &Item, cat: &Catalog) -> Result<(), String> {
    if item.action.kind != ActionKind::Command {
        return Ok(());
    }
    let Some(probe) = cat.rule(&item.rule).and_then(|r| r.probe.clone()).filter(|p| !p.is_empty()) else { return Ok(()) };
    let mut argv = probe.clone();
    if let Some(bin) = crate::util::which(&argv[0]) {
        argv[0] = bin.to_string_lossy().to_string();
    }
    match crate::util::run_probe(&argv, None, PROBE_TIMEOUT_SECS) {
        crate::util::Probe::Yes => Ok(()),
        crate::util::Probe::No(msg) => Err(format!(
            "`{}` said no{}; skipped",
            probe.join(" "),
            if msg.is_empty() { String::new() } else { format!(" ({})", msg) }
        )),
        crate::util::Probe::Unknown(why) => Err(format!("could not tell whether `{}` is ready ({}); skipped to be safe", probe.join(" "), why)),
    }
}

/// How long a probe may take before poo treats it as "could not tell".
const PROBE_TIMEOUT_SECS: u64 = 30;

/// Why `clean` would refuse an item before looking at the moment (running processes,
/// guards, probes): report-only, the tier limit, each risk against the mode, and the floor.
/// Plans use it too, so a plan lists only what `clean` with the same flags would clean.
pub fn admit_static(item: &Item, cat: &Catalog, mode: RiskLevel, max_tier: Option<Tier>) -> Result<Vec<String>, String> {
    let mut warnings = vec![];
    // Report-only items are never cleaned, in any mode.
    if item.report_only || cat.rule(&item.rule).map_or(false, |r| r.report_only) {
        return Err(report_only_message(item));
    }
    if let Some(limit) = max_tier {
        // The default limit (warm) is what --include-in-use lifts. A lower one was set on
        // purpose (--max-tier, an agent's autonomy tier, a schedule's cap) and holds in every mode.
        let lifts = limit.rank() >= Tier::Warm.rank();
        if item.tier.rank() > limit.rank() && (mode == RiskLevel::Standard || !lifts) {
            let what = match item.tier {
                Tier::Hot if lifts => "in use right now".to_string(),
                Tier::Review if lifts => "marked check first".to_string(),
                Tier::Protected if lifts => "kept".to_string(),
                t => format!("{} is above this run's limit ({})", t.label(), limit.label()),
            };
            return Err(if lifts { format!("{}; add --include-in-use to clean it anyway", what) } else { what });
        }
    }
    for r in &item.risks {
        if r.level > mode {
            return Err(format!("{} (needs {})", r.message, r.level.flag()));
        }
        if r.level > RiskLevel::Standard {
            warnings.push(format!("{}: {}", r.tag, r.message));
        }
    }
    warnings.extend(floor_check_rule(item, cat.rule(&item.rule), mode)?);
    Ok(warnings)
}

/// Why an item cannot be cleaned in this mode, or the warnings accepted to clean it.
pub fn admit(item: &Item, cat: &Catalog, opts: &CleanOptions, procs_list: &[Proc]) -> Result<Vec<String>, String> {
    // Snapshots are backups: never removed by a schedule or a hook, only when someone asks.
    let snapshot_cmd = item.action.command.as_ref().is_some_and(|c| c.iter().any(|a| a == "deletelocalsnapshots"));
    let report_only = item.report_only || cat.rule(&item.rule).is_some_and(|r| r.report_only);
    if snapshot_cmd && !report_only && (opts.actor.starts_with("schedule") || opts.actor.starts_with("hook")) {
        return Err("Time Machine snapshots are only removed when you ask, never on a schedule".into());
    }
    // Check-first and kept items (simulator runtimes, SDKs, models, data) are only removed
    // when someone picks them: never by a schedule or a hook, whatever plan or mode it runs.
    let scheduled = opts.actor.starts_with("schedule") || opts.actor.starts_with("hook");
    if matches!(item.tier, Tier::Review | Tier::Protected) && scheduled {
        return Err(format!("{}; only removed when you pick it, never on a schedule", if item.tier == Tier::Review { "marked check first" } else { "kept" }));
    }
    // Your own lists, as they are now.
    if !opts.safety.is_empty() {
        let tags = cat.rule(&item.rule).map(|r| r.tags.as_slice()).unwrap_or(&[]);
        let subject = crate::safety::Subject::of(item, tags);
        if let Some(why) = opts.safety.kept(&subject) {
            if opts.mode < RiskLevel::Danger || scheduled {
                return Err(format!("{} (safety.keep; needs --dangerously-include-protected)", why));
            }
        }
        if let Some(why) = opts.safety.check_first(&subject) {
            if scheduled || opts.unattended {
                return Err(format!("{}; only removed when someone picks it (safety.check_first)", why));
            }
            if opts.mode < RiskLevel::Force {
                return Err(format!("{} (safety.check_first; needs --include-in-use)", why));
            }
        }
    }
    let mut warnings = admit_static(item, cat, opts.mode, opts.max_tier)?;
    // Nobody picked it: the limit holds whatever mode was asked for, warm included.
    if let (true, Some(limit)) = (opts.unattended, opts.max_tier) {
        if item.tier.rank() > limit.rank() {
            return Err(format!("{} is above this run's limit ({}); only removed when someone picks it", item.tier.label(), limit.label()));
        }
    }
    if !item.path.contains("://") {
        if let Err(e) = still_matches(item, cat) {
            if opts.mode < RiskLevel::Danger || e == "no longer exists" {
                return Err(e);
            }
            warnings.push(e);
        }
    }
    if let Err(e) = run_guards(item, cat, procs_list) {
        if opts.mode < RiskLevel::Danger {
            return Err(format!("{} (needs --dangerously-include-protected)", e));
        }
        warnings.push(e);
    }
    // An app the rule names, started since the scan: same level as the scan's risk.
    let running_app = cat.rule(&item.rule).and_then(|r| r.running_apps.iter().find(|a| procs_list.iter().any(|p| &p.name == *a)));
    if let Some(app) = running_app {
        let e = format!("{} is open and may rewrite or crash on a missing cache", app);
        if opts.mode < RiskLevel::Danger {
            return Err(format!("{} (needs --dangerously-include-protected)", e));
        }
        warnings.push(format!("app-running: {}", e));
    }
    if item.action.kind == ActionKind::WorktreeRemove {
        warnings.extend(worktree_admit(item, cat, opts, procs_list)?);
    }
    Ok(warnings)
}

/// A clean cancelled before it started (while waiting for another clean): nothing done.
pub fn not_started(opts: &CleanOptions) -> CleanResult {
    let free = crate::fsutil::disk_info(&home()).free;
    CleanResult {
        cancelled: true,
        background_delete: false,
        erasing_bytes: 0,
        dry_run: opts.dry_run,
        mode: opts.mode,
        freed_bytes: 0,
        cleaned: 0,
        skipped: 0,
        failed: 0,
        disk_free_before: free,
        disk_free_after: free,
        results: vec![],
        snapshot_note: None,
        read_only: None,
    }
}

pub fn clean(items: &[Item], cat: &Catalog, opts: &CleanOptions) -> CleanResult {
    clean_with(items, cat, opts, None)
}

pub fn clean_with(items: &[Item], cat: &Catalog, opts: &CleanOptions, progress: Option<&dyn Fn(&CleanProgress)>) -> CleanResult {
    let forced;
    let opts = if read_only() && !opts.dry_run {
        forced = CleanOptions { dry_run: true, ..opts.clone() };
        &forced
    } else {
        opts
    };
    let total_count = items.len();
    let total_bytes: u64 = items.iter().map(|i| i.total_bytes).sum();
    let mut cancelled = false;
    if !opts.dry_run {
        crate::backup::enforce(&opts.backup);
        // Folders an interrupted clean moved aside go back (or to the reaper) first.
        crate::delete::recover_staging();
    }
    let before = crate::fsutil::disk_info(&home()).free;
    // Unknown means skip: without the process list poo cannot tell whether a build or an
    // app is using an item.
    let procs_known = procs::try_list();
    let mut procs_unknown = procs_known.is_none();
    let mut procs_list = procs_known.unwrap_or_default();
    // A long clean lists processes again, so a build started meanwhile is still seen.
    let mut procs_at = Instant::now();
    let mut results = vec![];
    let mut freed = 0u64;
    let mut erasing_bytes = 0u64;
    // Bytes of batch items nested in a worktree are counted on their own, not twice.
    let nested_in = |wt: &Item| -> u64 {
        let prefix = format!("{}/", wt.path);
        items.iter().filter(|o| o.path.starts_with(&prefix)).map(|o| o.bytes).sum()
    };
    // Nested artifacts first, worktrees last, so git worktree remove sees fewer files.
    let mut ordered: Vec<&Item> = items.iter().collect();
    ordered.sort_by_key(|i| (i.action.kind == ActionKind::WorktreeRemove, std::cmp::Reverse(i.path.len())));
    for item in ordered {
        if CANCEL.load(std::sync::atomic::Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        if let Some(cb) = progress {
            cb(&CleanProgress { event: "clean-progress", done: results.len(), total: total_count, freed_bytes: freed, total_bytes, current: item.name.clone(), status: "working".into() });
        }
        let mut res = ItemResult {
            id: item.id.clone(),
            path: item.path.clone(),
            name: item.name.clone(),
            status: "skipped".into(),
            bytes: if item.action.kind == ActionKind::WorktreeRemove { item.total_bytes.saturating_sub(nested_in(item)) } else { item.total_bytes },
            reason: None,
            warnings: vec![],
            notes: vec![],
        };
        if procs_at.elapsed() >= std::time::Duration::from_secs(2) {
            let fresh = procs::try_list();
            procs_unknown = fresh.is_none();
            procs_list = fresh.unwrap_or_default();
            procs_at = Instant::now();
        }
        let admitted = if procs_unknown {
            Err("could not read the list of running processes, so poo cannot tell whether something is using this; skipped to be safe".to_string())
        } else {
            admit(item, cat, opts, &procs_list)
        };
        match admitted {
            Err(e) => {
                if !opts.dry_run && (e.contains("could not tell") || procs_unknown) {
                    log_skip(item, &opts.actor, opts.mode, &e);
                    crate::telemetry::clean_skipped(item, &e, opts);
                }
                res.reason = Some(e);
                results.push(res);
                continue;
            }
            Ok(w) => res.warnings = w,
        }
        if let Err(e) = probe_ok(item, cat) {
            if !opts.dry_run && e.contains("could not tell") {
                log_skip(item, &opts.actor, opts.mode, &e);
                crate::telemetry::clean_skipped(item, &e, opts);
            }
            res.reason = Some(e);
            results.push(res);
            continue;
        }
        if opts.dry_run {
            res.status = "would-clean".into();
            freed += res.bytes;
            results.push(res);
            continue;
        }
        let mut notes = vec![];
        let mut erasing = false;
        match perform(item, cat, opts, &mut notes, &mut erasing) {
            // The owner's command ran but its folder did not shrink: what is left is what the
            // tool keeps on purpose (Homebrew keeps recent downloads). Not a clean, and not a
            // failure; the item stays listed with the reason.
            Ok(Some(0)) if item.total_bytes > 0 && item.meta.get("measure").and_then(|m| m.as_str()) == Some("path") => {
                let cmd = command_argv(item).map(|a| shown(&a)).unwrap_or_else(|| "its command".into());
                let why = format!("`{}` ran but removed nothing; what is left is what the tool keeps for now", cmd);
                log_skip(item, &opts.actor, opts.mode, &why);
                // Until the folder grows, scans stop offering what the tool will not let go.
                remember_kept(&item.path, item.total_bytes, &cmd);
                res.bytes = 0;
                res.reason = Some(why);
            }
            Ok(measured) => {
                if let Some(m) = measured {
                    res.bytes = m;
                }
                res.status = "cleaned".into();
                forget_kept(&item.path);
                freed += res.bytes;
                if erasing {
                    erasing_bytes += res.bytes;
                }
                log_history(item, &opts.actor, opts.mode, &notes, res.bytes);
            }
            Err(e) if e == GONE => {
                res.bytes = 0;
                res.reason = Some(e);
            }
            Err(e) => {
                log_failure(item, &opts.actor, opts.mode, &e);
                crate::telemetry::clean_failed(item, &e, opts);
                res.status = "failed".into();
                res.reason = Some(e);
            }
        }
        res.notes = notes;
        results.push(res);
    }
    if let Some(cb) = progress {
        let status = if cancelled { "cancelled" } else { "done" };
        cb(&CleanProgress { event: "clean-progress", done: results.len(), total: total_count, freed_bytes: freed, total_bytes, current: String::new(), status: status.into() });
    }
    if !opts.dry_run {
        // New backups may push past the budget.
        crate::backup::enforce(&opts.backup);
    }
    // A detached reaper erases what this clean (or an interrupted earlier one) buried.
    let graveyard_busy = !opts.dry_run && opts.background_delete && !crate::delete::pending().is_empty();
    if graveyard_busy {
        crate::delete::spawn_reaper();
    }
    let after = crate::fsutil::disk_info(&home()).free;
    let cleaned_bytes: u64 = results.iter().filter(|r| r.status == "cleaned").map(|r| r.bytes).sum();
    // Bytes the reaper is still erasing cannot show up as free space yet.
    let erased_bytes = cleaned_bytes.saturating_sub(erasing_bytes);
    let snapshot_note = (!opts.dry_run && erased_bytes > 2_000_000_000 && after < before + erased_bytes / 4)
        .then(snapshot_hint)
        .flatten();
    CleanResult {
        cancelled,
        background_delete: graveyard_busy,
        erasing_bytes,
        dry_run: opts.dry_run,
        mode: opts.mode,
        freed_bytes: freed,
        cleaned: results.iter().filter(|r| r.status == "cleaned" || r.status == "would-clean").count(),
        skipped: results.iter().filter(|r| r.status == "skipped").count(),
        failed: results.iter().filter(|r| r.status == "failed").count(),
        disk_free_before: before,
        disk_free_after: after,
        results,
        snapshot_note,
        read_only: (read_only() && opts.dry_run).then(|| READ_ONLY_NOTE.to_string()),
    }
}

/// Local Time Machine snapshots keep deleted files on disk until macOS thins them.
pub fn snapshot_hint() -> Option<String> {
    let out = run_capture(&["tmutil", "listlocalsnapshots", "/"], 10)?;
    snapshot_hint_for(&out)
}

/// Only Time Machine snapshots count: macOS update snapshots (com.apple.os.update-*) are
/// not thinned by tmutil, so naming them would point at a command that frees nothing.
fn snapshot_hint_for(listing: &str) -> Option<String> {
    let n = crate::providers::snapshots::parse_tmutil(listing).len();
    (n > 0).then(|| {
        format!(
            "Free space grew less than expected. {} may still hold deleted files until macOS thins them. To reclaim it now: tmutil thinlocalsnapshots / 999999999999 4",
            crate::util::plural(n as u64, "local Time Machine snapshot")
        )
    })
}

#[cfg(test)]
#[test]
fn snapshot_hint_counts_only_time_machine_snapshots() {
    let updates = "Snapshots for disk /:\ncom.apple.os.update-5D8B1E2C\ncom.apple.os.update-9A0F3B7D\n";
    assert_eq!(snapshot_hint_for(updates), None);
    let mixed = format!("{}com.apple.TimeMachine.2026-12-05-101500.local\n", updates);
    assert!(snapshot_hint_for(&mixed).unwrap().contains("1 local Time Machine snapshot may"));
}

/// Items skipped because a probe or guard could not answer are kept in the history with
/// zero bytes, so "why was this left?" has an answer later.
fn log_skip(item: &Item, actor: &str, mode: RiskLevel, reason: &str) {
    append_history(serde_json::json!({
        "at": now(),
        "actor": actor,
        "mode": mode,
        "status": "skipped",
        "reason": reason,
        "id": item.id,
        "path": item.path,
        "name": item.name,
        "rule": item.rule,
        "bucket": item.bucket,
        "tier": item.tier,
        "bytes": 0,
    }));
}

/// How long a folder whose owner's command removed nothing stays off the offer list.
pub const KEPT_FOR: i64 = 7 * 86400;

/// A folder its owner's clean command ran on and left as it was.
#[derive(Debug, Clone, Serialize, serde::Deserialize, PartialEq)]
pub struct Kept {
    pub at: i64,
    pub bytes: u64,
    /// The command, as shown (`brew cleanup --prune=14`).
    pub command: String,
}

impl Kept {
    /// Still kept: recent, and the folder has not grown past what the tool left (10% slack).
    pub fn holds(&self, bytes_now: u64, now: i64) -> bool {
        now - self.at < KEPT_FOR && bytes_now <= self.bytes + self.bytes / 10
    }
}

fn kept_file() -> PathBuf {
    state_dir().join("kept-by-tool.json")
}

/// Folders, by path, whose owner's command last removed nothing.
pub fn kept_by_tool() -> std::collections::HashMap<String, Kept> {
    std::fs::read(kept_file()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

fn save_kept(m: &std::collections::HashMap<String, Kept>) {
    let f = kept_file();
    let _ = std::fs::create_dir_all(f.parent().unwrap());
    if let Ok(data) = serde_json::to_vec(m) {
        let tmp = f.with_extension(format!("json.tmp-{}", std::process::id()));
        if std::fs::write(&tmp, data).is_ok() {
            let _ = std::fs::rename(tmp, f);
        }
    }
}

fn remember_kept(path: &str, bytes: u64, command: &str) {
    let mut m = kept_by_tool();
    let t = now();
    m.retain(|_, k| t - k.at < KEPT_FOR);
    m.insert(path.to_string(), Kept { at: t, bytes, command: command.to_string() });
    save_kept(&m);
}

fn forget_kept(path: &str) {
    let mut m = kept_by_tool();
    if m.remove(path).is_some() {
        save_kept(&m);
    }
}

/// Appends one line in a single write, so cleans running side by side never interleave.
fn append_history(line: serde_json::Value) {
    let p = state_dir().join("history.jsonl");
    let _ = std::fs::create_dir_all(p.parent().unwrap());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
        let _ = f.write_all(format!("{}\n", line).as_bytes());
    }
}

fn log_history(item: &Item, actor: &str, mode: RiskLevel, notes: &[String], bytes: u64) {
    append_history(serde_json::json!({
        "at": now(),
        "actor": actor,
        "mode": mode,
        "id": item.id,
        "path": item.path,
        "name": item.name,
        "rule": item.rule,
        "bucket": item.bucket,
        "tier": item.tier,
        "bytes": bytes,
        "notes": notes,
    }));
}

/// Failed items are kept in the history with zero bytes and the error, so a clean that
/// "did nothing" can be traced afterwards (`poo history`).
fn log_failure(item: &Item, actor: &str, mode: RiskLevel, reason: &str) {
    append_history(serde_json::json!({
        "at": now(),
        "actor": actor,
        "mode": mode,
        "status": "failed",
        "reason": reason,
        "id": item.id,
        "path": item.path,
        "name": item.name,
        "rule": item.rule,
        "bucket": item.bucket,
        "tier": item.tier,
        "bytes": 0,
    }));
}

pub fn history(limit: usize) -> Vec<serde_json::Value> {
    let p = state_dir().join("history.jsonl");
    let text = std::fs::read_to_string(p).unwrap_or_default();
    let mut v: Vec<serde_json::Value> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    v.reverse();
    v.truncate(limit);
    v
}
