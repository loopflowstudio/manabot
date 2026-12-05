"""Capture one pre-MTG-452 pairing card-evidence blob for compatibility tests."""
import sys
from pathlib import Path
import tempfile
import torch
from etude.eval.records import Code, Match, checkpoint_player
from manabot.env.observation import ObservationSpace
from manabot.eval import pairing
from manabot.infra.config import ObservationConfig
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.matchup import AuthoredMatchup
from tests.eval.test_pairing_play import fixture_checkpoint
import os

torch.set_num_threads(1)
out = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    os.environ["ETUDE_OUTPUT_DIR"] = str(tmp)
    matchup = AuthoredMatchup(pack_key="mtg122-complexity-v1", role_a="l1_swift", role_b="l1_heavy")
    from manabot.env.match import Match as EnvMatch
    ref = fixture_checkpoint(tmp, 19, ObservationSpace(ObservationConfig()), setup=EnvMatch(matchup.match()).to_rust())
    heuristic = Code(name="heuristic", source=heuristic_source_paths(), config={"version": HEURISTIC_VERSION})
    match = Match(players=(checkpoint_player(ref), heuristic), games=4)
    result = pairing.play_pairing(match, pairing.PairingSpec(matchup, 1, "cross", 60, "fixture-pairing"))
    blobs = sorted(result.blobs, key=len)
    out.write_bytes(blobs[0])
    print(len(blobs[0]), [len(b) for b in blobs])
    print([ (r["evidence_sha256"], r["evidence_bytes"], r["game"]) for r in result.tables["card_plays"] if r["seat"]==0])
