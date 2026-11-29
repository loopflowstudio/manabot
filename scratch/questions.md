# Questions

- Ship review kept the assumption that no closed recording predating MTG-511
  needs playback on current builds. The changed card IDs can trigger a replay
  digest error. Closed play shipped in `230b2f563b`. If a retained recording
  needs compatibility, use it as the fixture.
