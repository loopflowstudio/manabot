"""Read the same positions and metadata as Academy's Replay screen."""

from managym.academy import server


def choice_at(trace_id, event, reveal=False):
    return server.get_recording_position(trace_id, f"choice:{event}", reveal=reveal)


def recording_index(trace_id):
    return server.get_recording_index(trace_id, offset=0, limit=100)


def choices(game):
    return [event for event in game.trace.events if event.decision is not None]
