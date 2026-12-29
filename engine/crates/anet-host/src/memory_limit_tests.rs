use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

const GIB: u64 = 1 << 30;

/// A folder with a process file and a mount of groups, laid out as Linux
/// shows them.
struct Machine {
    root: PathBuf,
}

impl Machine {
    fn new(memberships: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "anet-memory-limit-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(root.join("groups")).unwrap();
        std::fs::write(root.join("process"), memberships).unwrap();
        Self { root }
    }

    fn v2(group: &str) -> Self {
        let machine = Self::new(&format!("0::{group}\n"));
        machine.write("cgroup.controllers", "cpu memory\n")
    }

    fn write(self, file: &str, text: &str) -> Self {
        let file = self.file(file);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
        self
    }

    fn file(&self, file: &str) -> PathBuf {
        self.root.join("groups").join(file)
    }

    fn read(&self) -> io::Result<Option<MemoryLimit>> {
        smallest_limit(
            &self.root.join("process"),
            &self.root.join("groups"),
            Path::to_path_buf,
        )
    }

    fn limit_is(&self, bytes: u64, file: &str) {
        assert_eq!(
            self.read().unwrap(),
            Some(MemoryLimit {
                bytes,
                file: self.file(file)
            })
        );
    }

    fn error_names(&self, file: &str) {
        let error = self.read().unwrap_err().to_string();
        let file = self.file(file).display().to_string();
        assert!(error.contains(&file), "{error}");
    }
}

impl Drop for Machine {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.root).unwrap();
    }
}

fn gib(count: u64) -> String {
    format!("{}\n", count * GIB)
}

#[test]
fn the_smallest_limit_on_the_way_up_counts() {
    Machine::v2("/a/b")
        .write("a/b/memory.max", &gib(3))
        .write("a/memory.max", &gib(8))
        .limit_is(3 * GIB, "a/b/memory.max");
    Machine::v2("/a/b")
        .write("a/b/memory.max", &gib(8))
        .write("a/memory.max", &gib(3))
        .limit_is(3 * GIB, "a/memory.max");
    Machine::v2("/a/b")
        .write("a/b/memory.max", "max\n")
        .write("a/memory.max", &gib(5))
        .limit_is(5 * GIB, "a/memory.max");
    Machine::v2("/a")
        .write("a/memory.max", &gib(4))
        .write("a/memory.high", &gib(2))
        .limit_is(2 * GIB, "a/memory.high");
}

#[test]
fn a_neighbouring_group_does_not_count() {
    let machine = Machine::v2("/a").write("b/memory.max", &gib(1));
    assert_eq!(machine.read().unwrap(), None);
}

#[test]
fn a_private_namespace_has_its_limit_at_the_mount() {
    Machine::v2("/")
        .write("memory.max", &gib(3))
        .limit_is(3 * GIB, "memory.max");
}

#[test]
fn a_group_name_may_hold_a_colon() {
    Machine::v2("/a:b")
        .write("a:b/memory.max", &gib(3))
        .limit_is(3 * GIB, "a:b/memory.max");
}

#[test]
fn version_one_is_read_from_its_memory_controller() {
    let memberships = "5:cpu,cpuacct:/other\n4:memory:/docker/x\n0::/docker/x\n";
    Machine::new(memberships)
        .write("memory/cgroup.procs", "1\n")
        .write("memory/docker/x/memory.limit_in_bytes", &gib(3))
        .write("memory/memory.limit_in_bytes", "9223372036854771712\n")
        .limit_is(3 * GIB, "memory/docker/x/memory.limit_in_bytes");
    // Docker shows the host's path and mounts the container's own group.
    Machine::new(memberships)
        .write("memory/cgroup.procs", "1\n")
        .write("memory/memory.limit_in_bytes", &gib(3))
        .limit_is(3 * GIB, "memory/memory.limit_in_bytes");
}

#[test]
fn nothing_is_guessed_where_no_limit_can_be_seen() {
    let without_limits = Machine::v2("/a/b");
    assert_eq!(without_limits.read().unwrap(), None);
    let no_mount = Machine::new("0::/\n").write("memory.max", &gib(3));
    assert_eq!(no_mount.read().unwrap(), None);
    let outside = Machine::v2("/../a")
        .write("a/memory.max", &gib(3))
        .write("memory.max", &gib(3));
    assert_eq!(outside.read().unwrap(), None);
    let no_entry = Machine::new("5:cpu:/a\n")
        .write("memory/cgroup.procs", "1\n")
        .write("memory/memory.limit_in_bytes", &gib(3));
    assert_eq!(no_entry.read().unwrap(), None);
    let no_process_file = smallest_limit(
        Path::new("/no/such/process/file"),
        Path::new("/no/such/mount"),
        Path::to_path_buf,
    );
    assert_eq!(no_process_file.unwrap(), None);
}

#[test]
fn a_limit_that_cannot_be_understood_is_an_error_naming_the_file() {
    for text in ["", "3g\n", "-1\n", "3 4\n"] {
        Machine::v2("/a")
            .write("a/memory.max", text)
            .error_names("a/memory.max");
    }
    let folder_in_its_place = Machine::v2("/a").write("a/memory.max/x", "");
    folder_in_its_place.error_names("a/memory.max");
}

#[test]
fn system_services_run_beside_the_first_process() {
    for (first_process, services) in [
        ("/init.scope", "/system.slice"),
        ("/", "/system.slice"),
        ("/docker/x/init.scope", "/docker/x/system.slice"),
        ("/docker/x", "/docker/x/system.slice"),
    ] {
        assert_eq!(
            system_services_group(Path::new(first_process)),
            Path::new(services)
        );
    }
}
