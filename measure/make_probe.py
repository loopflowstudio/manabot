from pathlib import Path
import difflib

root = Path("managym/src/flow")
patch = []
def save(name, old, new):
    assert new != old
    patch.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=f"a/{root}/{name}",tofile=f"b/{root}/{name}"))

p = root/"layers.rs"
old = s = p.read_text()
s = s.replace('    pub removes_abilities: bool,', '''    pub static_candidates: &'a [PermanentId],
    pub removes_abilities: bool,''',1)
s = s.replace('    #[inline]\n    pub fn take_slot', '''    pub fn static_view(&self, id: PermanentId) -> (PlayerId, &Characteristics) {
        let object = self.objects[id.0].as_ref().unwrap();
        let view = if object.view_index == SEED_VIEW {
            self.seeds[id.0].as_ref().unwrap().view.as_ref()
        } else {
            self.owned_views[object.view_index as usize].as_ref().unwrap()
        };
        (object.controller, view)
    }

    #[inline]
    pub fn take_slot''',1)
s = s.replace('struct LayerScratch {\n','''struct LayerScratch {
    sources: StaticSourceIndex,
''')
i=s.index('/// Thread-local scratch reused')
s=s[:i]+'''#[derive(Default)]
struct StaticSourceIndex {
    generators: Vec<PermanentId>,
    record_hosts: Vec<PermanentId>,
    statics: Vec<PermanentId>,
}

'''+s[i:]
s=s.replace('        objects,\n        owned_views,\n        live,\n        nodes,','        sources,\n        objects,\n        owned_views,\n        live,\n        nodes,',1)
s=s.replace('    let has_effects = !game.state.effects.is_empty();','''    sources.generators.clear();
    sources.statics.clear();
    sources.record_hosts.clear();
    for record in game.state.effects.as_slice() {
        if let crate::state::effect::Affected::Object(object) = record.affected {
            if let Some(id) = game.state.permanent_of(object) {
                sources.record_hosts.push(id);
            }
        }
    }
    sources.record_hosts.sort_unstable();
    sources.record_hosts.dedup();
    let mut record_hosts = sources.record_hosts.iter().copied().peekable();''')
s=s.replace('        live.push(id);','''        live.push(id);
        if !seed.statics.is_empty() {
            sources.statics.push(id);
        }
        let has_records = record_hosts.next_if_eq(&id).is_some();
        if !retain_sources || !seed.nodes.is_empty() || !p.counters.is_empty()
            || input.entry(id).is_some() || has_records
        {
            sources.generators.push(id);
        }
    }
    for &id in &sources.generators {
        let slot = id.0;
        let p = input.permanent(id);
        let seed = seeds[slot].as_ref().unwrap();''',1)
s=s.replace('        } else if has_effects {','''        } else if if retain_sources {
            sources.record_hosts.binary_search(&id).is_ok()
        } else {
            !game.state.effects.is_empty()
        } {''',1)
s=s.replace('                for &id in eval.targets {\n                    // CR 613.4c','                for &id in &sources.generators {\n                    // CR 613.4c',1)
s=s.replace('    for &id in eval.targets {\n        let (view_index, dirty)', '''    let printed_sources = sources.statics.len();
    for &id in eval.targets {
        let (view_index, dirty)''',1)
s=s.replace('            let mut view = if view_index != SEED_VIEW {','''            if dirty & DIRTY_STATICS != 0 && !statics.is_empty()
                && seeds_slice[id.0].as_ref().unwrap().statics.is_empty()
            {
                sources.statics.push(id);
            }
            let mut view = if view_index != SEED_VIEW {''',1)
s=s.replace('    build(EvaluatedBoard {','''    if sources.statics.len() != printed_sources {
        sources.statics.sort_unstable();
    }
    build(EvaluatedBoard {
        static_candidates: if retain_sources { &sources.statics } else { live },''',1)
save(p.name,old,s)
p=root/"statics.rs"
old=s=p.read_text()
i=s.index('                if !entry.view.static_abilities.is_empty() {')
j=s.index('                if (entry.view.keywords',i)
inner=s[s.index('                    let mut has_static',i):s.rindex('                }',i,j)]
inner='\n'.join(line[4:] for line in inner.rstrip().splitlines())
inner=inner.replace('&entry.view.static_abilities','&view.static_abilities')
s=s[:i]+s[j:]
i=s.index('            let mut day_night_bound = Vec::new();',s.index('    fn compute_board('))
s=s[:i]+'''            for &id in evaluated.static_candidates {
                let permanent = self.state.permanents[id].as_ref().unwrap();
                let (controller, view) = evaluated.static_view(id);
'''+inner+'\n            }\n'+s[i:]
save(p.name,old,s)
Path(__file__).with_name("candidate.patch").write_text("".join(patch))
