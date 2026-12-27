//! Files beside the checkpoints: named, copied, and only then removed with the rest.
use super::*;
use ml_exp_core::{
    checkpoints::archive::Receipt,
    slurm::staging::{
        CheckpointSync, Reclaim, ReclaimOperation, STATE_FILES_LIMIT, StateFiles, SyncResult,
        state_files_document,
    },
};
use serde_json::Value;

const NOW: &str = "2026-12-27T00:00:00Z";
const PATTERN: &str = "weights/step_*.pt";

struct Ended {
    _temp: tempfile::TempDir,
    config: Config,
    root: std::path::PathBuf,
    context: Context,
    archives: Vec<(Value, Receipt)>,
}
impl Ended {
    /// An ended Attempt with one archived checkpoint and a cache in its state/.
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let attempt = temp
            .path()
            .canonicalize()
            .unwrap()
            .join("runs/demo/train/attempts/attempt-001");
        let config = config(&attempt);
        let root = attempt.join("state");
        let context = Context {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            source_id: format!("source.{}", "a".repeat(64)),
            image_id: format!("sha256:{}", "b".repeat(64)),
            storage_scope: format!("sha256:{}", "c".repeat(64)),
            state_root: root.to_str().unwrap().into(),
        };
        let mut ended = Self {
            _temp: temp,
            config,
            root,
            context,
            archives: Vec::new(),
        };
        ended.write("weights/step_10.pt", b"weights");
        ended.write("cache/compiled.so", b"disposable");
        // The trainer deleted the weights of step 5 before their copy.
        ended.write(".checkpoint-staging/step-5/work/config.yaml", b"a: 1");
        // A model hub keeps links in its cache. What they point to is not part of state/.
        fs::write(attempt.join("shared.bin"), b"shared").unwrap();
        for target in ["compiled.so", "missing", "../../shared.bin"] {
            let name = format!("cache/{}.link", target.replace('/', "-"));
            symlink(target, ended.root.join(name)).unwrap();
        }
        let sha256 = ml_exp_io::sha256_file(&ended.root.join("weights/step_10.pt")).unwrap();
        let ready = json!({"step":10,"files":[
            {"path":"weights/step_10.pt","bytes":7,"sha256":sha256}]});
        ended.archive(&ready);
        ended
    }
    fn write(&self, path: &str, bytes: &[u8]) {
        let path = self.root.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }
    /// The copy that the server records once the store has every part.
    fn archive(&mut self, ready: &Value) {
        let document = state_files_document(&self.context, ready).unwrap();
        let receipt = Receipt::new(&document, NOW, vec![1]).unwrap();
        self.archives.push((document, receipt));
    }
    fn send(&self, request: &CheckpointSync) -> SyncResult {
        let mut reply = Vec::new();
        let request = serde_json::to_vec(request).unwrap();
        crate::cloud_checkpoints::sync_slurm(request.as_slice(), &mut reply).unwrap();
        serde_json::from_slice(&reply).unwrap()
    }
    fn look(&self) -> SyncResult {
        self.send(&CheckpointSync::StateFiles(Box::new(StateFiles {
            state_root: self.context.state_root.clone(),
            pattern: PATTERN.into(),
            archives: self.archives[..1].to_vec(),
        })))
    }
    fn purge(&self) -> SyncResult {
        self.send(&CheckpointSync::Reclaim(Box::new(Reclaim {
            plan: plan(&self.config, Selection::State, 'e'),
            pattern: PATTERN.into(),
            archives: self.archives.clone(),
            operation: ReclaimOperation::PurgeState,
        })))
    }
}

#[test]
fn a_leftover_goes_with_the_state_only_after_its_copy() {
    let mut ended = Ended::new();
    assert!(matches!(ended.look(), SyncResult::Idle));
    ended.write("work/eval/result.json", b"{}");
    ended.write("work/eval/empty.log", b"");
    let SyncResult::Ready(ready) = ended.look() else {
        panic!("both files need a copy");
    };
    assert_eq!(ready["step"], 11);
    let mut paths: Vec<_> = ready["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| file["path"].as_str().unwrap())
        .collect();
    paths.sort_unstable();
    assert_eq!(paths, ["work/eval/empty.log", "work/eval/result.json"]);
    assert!(matches!(ended.purge(), SyncResult::Protected));

    ended.archive(&ready);
    // Somebody writes to the file after its copy. The copy no longer covers it.
    ended.write("work/eval/result.json", b"[]");
    assert!(matches!(ended.purge(), SyncResult::Protected));
    assert!(ended.root.join("weights/step_10.pt").exists());

    let SyncResult::Ready(ready) = ended.look() else {
        panic!("the new content needs a copy");
    };
    ended.archives.truncate(1);
    ended.archive(&ready);
    assert!(matches!(ended.purge(), SyncResult::Reclaimed { .. }));
    assert!(!ended.root.exists());
    let shared = ended.root.parent().unwrap().join("shared.bin");
    assert_eq!(fs::read(shared).unwrap(), b"shared");
    // The answer of that removal was lost, and the server looks again.
    assert!(matches!(ended.look(), SyncResult::Idle));
}

#[test]
fn what_cannot_have_a_copy_holds_the_state() {
    let held = |change: &dyn Fn(&Ended)| {
        let ended = Ended::new();
        ended.write("work/eval/result.json", b"{}");
        change(&ended);
        assert!(matches!(ended.look(), SyncResult::Protected));
        assert!(matches!(ended.purge(), SyncResult::Protected));
        assert!(ended.root.join("weights/step_10.pt").exists());
    };
    held(&|e| symlink("result.json", e.root.join("work/eval/latest.json")).unwrap());
    held(&|e| e.write("work/.hidden/config.yaml", b"a: 1"));
    held(&|e| {
        let staged = ".checkpoint-staging/step-5/weights/step_5.pt";
        e.write(staged, b"weights");
    });
    // Weights that nobody registered, and registered ones that somebody changed.
    held(&|e| e.write("weights/step_20.pt", b"weights"));
    held(&|e| e.write("weights/step_10.pt", b"longer weights"));
    held(&|e| {
        for index in 0..=STATE_FILES_LIMIT {
            e.write(&format!("work/many/{index}.txt"), b"x");
        }
    });
}
