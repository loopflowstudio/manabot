//! Private replay encoding, execution and verification for a saved game boundary.
use super::*;
use serde::{Deserialize, Serialize};

impl GameSnapshot {
    /// Export private replay inputs, or fail if a mutation broke the prefix.
    pub fn to_replay_json(&self) -> Result<String, AgentError> {
        let provenance = self.provenance.as_ref().ok_or_else(|| {
            AgentError("snapshot has no replayable prefix after an unjournaled mutation".into())
        })?;
        SnapshotReplay {
            replay_digest: String::new(),
            schema: Schema::Snapshot,
            object_candidate_frames: self
                .candidates
                .keys()
                .map(|addr| addr.decision_fingerprint.clone())
                .collect(),
            terminal: self.state.is_game_over(),
            managym_version: env!("CARGO_PKG_VERSION").into(),
            card_digest: default_content_pack().content_digest(),
            seed: self.reset_seed,
            state_digest: self.state_digest().into(),
            provenance: provenance.clone(),
        }
        .into_json()
    }

    /// Rebuild the position from private inputs and verify its rules digest.
    pub fn from_replay_json(raw: &str) -> Result<Self, AgentError> {
        let replay = SnapshotReplay::from_json(raw)?;
        let with_catalog = |mut error: AgentError| {
            if replay.card_digest != default_content_pack().content_digest() {
                error.0.push_str(&format!(
                    "; snapshot cards differ: written by managym {} cards {}",
                    replay.managym_version, replay.card_digest
                ));
            }
            error
        };
        let env = replay
            .provenance
            .replay_prefix(
                replay.seed,
                replay.provenance.actions.len(),
                replay.object_candidate_frames,
            )
            .map_err(with_catalog)?;
        if env.is_game_over() != replay.terminal {
            return Err(with_catalog(AgentError(
                "snapshot terminal status mismatch".into(),
            )));
        }
        let snapshot = env.snapshot().map_err(with_catalog)?;
        if snapshot.state_digest() != replay.state_digest {
            return Err(with_catalog(AgentError(
                "snapshot state_digest mismatch".into(),
            )));
        }
        Ok(snapshot)
    }

    #[cfg(feature = "python")]
    pub fn check_replay(raw: &str) -> Result<(), AgentError> {
        SnapshotReplay::from_json(raw).map(|_| ())
    }
}

#[derive(Serialize, Deserialize)]
enum Schema {
    #[serde(rename = "managym-snapshot-v1")]
    Snapshot,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotReplay {
    replay_digest: String,
    schema: Schema,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    object_candidate_frames: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    terminal: bool,
    managym_version: String,
    seed: u64,
    card_digest: String,
    state_digest: String,
    #[serde(flatten)]
    provenance: GameProvenance,
}

/// The rules digest intentionally excludes chooser policies and memory capture.
/// Bind all replay fields as well so editing those cannot silently change the
/// next step. Canonical object key order makes this independent of formatting.
impl SnapshotReplay {
    fn into_json(mut self) -> Result<String, AgentError> {
        self.replay_digest = self.digest()?;
        serde_json::to_string(&self).map_err(|e| AgentError(e.to_string()))
    }

    fn from_json(raw: &str) -> Result<Self, AgentError> {
        let replay: Self = serde_json::from_str(raw)
            .map_err(|e| AgentError(format!("invalid snapshot replay: {e}")))?;
        if replay.digest()? != replay.replay_digest {
            return Err(AgentError("snapshot replay_digest mismatch".into()));
        }
        let provenance = &replay.provenance;
        if provenance.decision_memory_include_own && !provenance.decision_memory {
            return Err(AgentError(
                "invalid initial decision memory settings".into(),
            ));
        }
        if provenance
            .interventions
            .last()
            .is_some_and(|item| item.at_action > provenance.actions.len())
            || provenance
                .interventions
                .windows(2)
                .any(|pair| pair[0].at_action > pair[1].at_action)
        {
            return Err(AgentError("invalid snapshot intervention offset".into()));
        }
        Ok(replay)
    }

    fn digest(&self) -> Result<String, AgentError> {
        let mut canonical = serde_json::to_value(self).map_err(|e| AgentError(e.to_string()))?;
        canonical
            .as_object_mut()
            .expect("snapshot replay is an object")
            .remove("replay_digest");
        let bytes = serde_json::to_vec(&canonical).map_err(|e| AgentError(e.to_string()))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved_replay() -> serde_json::Value {
        let mut source = Env::new(42, true, false);
        source
            .reset(
                ["a", "b"]
                    .map(|name| PlayerConfig::new(name, BTreeMap::from([("Forest".into(), 20)])))
                    .to_vec(),
            )
            .unwrap();
        let raw = source.snapshot().unwrap().to_replay_json().unwrap();
        serde_json::from_str(&raw).unwrap()
    }

    #[test]
    fn checked_replay_reports_the_first_divergent_boundary() {
        let fields = saved_replay();
        for (key, bad, reason) in [
            ("actions", serde_json::json!([0, 999]), "action 1"),
            (
                "interventions",
                serde_json::json!([{"at_action": 1, "op":"reseed", "seed":9}]),
                "offset",
            ),
            ("state_digest", serde_json::json!("bad"), "state_digest"),
        ] {
            let mut invalid = fields.clone();
            invalid[key] = bad;
            let replay: SnapshotReplay = serde_json::from_value(invalid).unwrap();
            let raw = replay.into_json().unwrap();
            let error = GameSnapshot::from_replay_json(&raw)
                .err()
                .expect("invalid replay");
            assert!(error.to_string().contains(reason), "{error}");
        }
    }

    #[test]
    fn replay_admission_uses_state_digest_across_catalogs() {
        let mut fields = saved_replay();
        let local_catalog = fields["card_digest"].clone();
        fields["card_digest"] = "other-catalog".into();
        let error = GameSnapshot::from_replay_json(&fields.to_string())
            .err()
            .unwrap();
        assert_eq!(error.0, "snapshot replay_digest mismatch");

        fields["managym_version"] = "0.0.1".into();
        let resign = |fields| {
            let replay: SnapshotReplay = serde_json::from_value(fields).unwrap();
            replay.into_json().unwrap()
        };
        let snapshot = GameSnapshot::from_replay_json(&resign(fields.clone())).unwrap();
        assert_eq!(
            snapshot.state_digest(),
            fields["state_digest"].as_str().unwrap()
        );

        let suffix = "; snapshot cards differ: written by managym 0.0.1 cards other-catalog";
        let mut unknown_card = fields.clone();
        unknown_card["player_configs"][0]["decklist"] = serde_json::json!({"Unknown card": 20});
        let mut unknown_sideboard_card = fields.clone();
        unknown_sideboard_card["player_configs"][0]["sideboard"] =
            serde_json::json!({"Unknown card": 1});
        let mut wrong_terminal = fields.clone();
        wrong_terminal["terminal"] = true.into();
        let mut wrong_digest = fields.clone();
        wrong_digest["state_digest"] = "old rules digest".into();
        for (mut invalid, reason) in [
            (unknown_card, "unknown card in decklist: Unknown card"),
            (
                unknown_sideboard_card,
                "invalid sideboard card: Unknown card",
            ),
            (wrong_terminal, "snapshot terminal status mismatch"),
            (wrong_digest, "snapshot state_digest mismatch"),
        ] {
            let error = GameSnapshot::from_replay_json(&resign(invalid.clone()))
                .err()
                .unwrap();
            assert_eq!(error.0, format!("{reason}{suffix}"));
            invalid["card_digest"] = local_catalog.clone();
            let error = GameSnapshot::from_replay_json(&resign(invalid))
                .err()
                .unwrap();
            assert_eq!(error.0, reason);
        }
    }
}
