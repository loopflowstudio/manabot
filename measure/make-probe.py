from difflib import unified_diff
from pathlib import Path

changes = {}
story = Path("managym/src/flow/enduring_story.rs")
s = story.read_text()
s = s.replace("    pub(crate) fn sync_enduring_story", '    #[cfg_attr(feature = "benchmark", track_caller)]\n    pub(crate) fn sync_enduring_story')
s = s.replace("        let earned = ", '''        // Disposable measurement candidate for externally verified Storied-free fixtures.
        #[cfg(not(feature = "benchmark"))]
        { return; }
        #[cfg(feature = "benchmark")]
        let (site, before) = {
            let site = match std::panic::Location::caller().file().rsplit('/').next().unwrap() {
                "triggers.rs" if std::panic::Location::caller().line() == 905 => 0,
                "triggers.rs" => 1,
                "stabilization.rs" => 2,
                "scenario.rs" => 3,
                _ => panic!("unclassified story caller"),
            };
            thread_local! { static BYPASS: bool = std::env::var_os("DIAGNOSTIC_BYPASS_STORY").is_some(); }
            let before = crate::benchmark_layers::snapshot().boards;
            crate::benchmark_layers::record(|m| m.story_calls[site] += 1);
            if BYPASS.with(|v| *v) { return; }
            (site, before)
        };
        let earned = ''')
s = s.replace("            if board.storied", '''            #[cfg(feature = "benchmark")]
            crate::benchmark_layers::record(|m| {
                m.story_builds[site] += m.boards - before;
                m.story_present[site] += u64::from(board.storied != [false; 2]);
            });
            if board.storied''')
changes[story] = s
metrics = Path("managym/src/benchmark_layers.rs")
changes[metrics] = metrics.read_text().replace("    pub boards: u64,", "    pub boards: u64,\n    pub story_calls: [u64; 4],\n    pub story_builds: [u64; 4],\n    pub story_present: [u64; 4],")
states = Path("managym/examples/bench_states.rs")
changes[states] = states.read_text().replace('            if sample == 0 {\n                digest.update(', '''            work["story"] = json!({"calls":counters.story_calls,"builds":counters.story_builds,"present":counters.story_present});
            if sample == 0 {
                digest.update(''')
for path, content in changes.items():
    assert content != path.read_text()
    print("".join(unified_diff(path.read_text().splitlines(True), content.splitlines(True), fromfile=f"a/{path}", tofile=f"b/{path}")), end="")
