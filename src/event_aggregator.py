import pandas as pd


def aggregate_person_risk_events(
    frame_rows: list[dict],
    max_gap_seconds: float = 1.0,
) -> list[dict]:
    """
    Aggregates frame-level risk rows into person-level risk events.

    This version splits events when:
    - the person goes back to OK
    - the risk level changes: WARNING -> HIGH, HIGH -> WARNING
    - there is a large time gap

    So WARNING and HIGH are counted as separate temporal events.
    """
    if not frame_rows:
        return []

    df = pd.DataFrame(frame_rows)

    if df.empty:
        return []

    required = {"person_id", "risk_level", "timestamp_seconds", "frame_index"}

    if not required.issubset(set(df.columns)):
        return []

    df = df.sort_values(["person_id", "timestamp_seconds"])

    events = []
    active_events: dict[int, dict] = {}
    event_id = 1

    def close_event(person_id: int, end_time_s: float, end_frame: int):
        nonlocal active_events

        if person_id not in active_events:
            return

        event = active_events.pop(person_id)

        event["end_time_s"] = round(end_time_s, 2)
        event["end_frame"] = end_frame
        event["duration_s"] = round(
            event["end_time_s"] - event["start_time_s"],
            2,
        )

        messages = event.get("messages", set())
        event["messages"] = " | ".join(sorted(msg for msg in messages if msg))

        events.append(event)

    for _, row in df.iterrows():
        person_id = int(row["person_id"])
        risk_level = str(row["risk_level"])
        timestamp_s = float(row["timestamp_seconds"])
        frame_index = int(row["frame_index"])

        confidence = row.get("yolo_person_confidence")
        message = row.get("message", "")

        # OK closes any active event for this person
        if risk_level == "OK":
            close_event(
                person_id=person_id,
                end_time_s=timestamp_s,
                end_frame=frame_index,
            )
            continue

        # WARNING / HIGH only from here
        if person_id not in active_events:
            active_events[person_id] = {
                "event_id": event_id,
                "person_id": person_id,
                "risk_level": risk_level,
                "start_time_s": round(timestamp_s, 2),
                "end_time_s": round(timestamp_s, 2),
                "duration_s": 0.0,
                "start_frame": frame_index,
                "end_frame": frame_index,
                "frame_count": 1,
                "max_confidence": confidence,
                "messages": {message} if message else set(),
            }
            event_id += 1
            continue

        event = active_events[person_id]

        time_gap = timestamp_s - float(event["end_time_s"])
        risk_changed = risk_level != event["risk_level"]

        # Split event if risk level changes or gap is too large
        if risk_changed or time_gap > max_gap_seconds:
            close_event(
                person_id=person_id,
                end_time_s=event["end_time_s"],
                end_frame=event["end_frame"],
            )

            active_events[person_id] = {
                "event_id": event_id,
                "person_id": person_id,
                "risk_level": risk_level,
                "start_time_s": round(timestamp_s, 2),
                "end_time_s": round(timestamp_s, 2),
                "duration_s": 0.0,
                "start_frame": frame_index,
                "end_frame": frame_index,
                "frame_count": 1,
                "max_confidence": confidence,
                "messages": {message} if message else set(),
            }
            event_id += 1
            continue

        # Same person, same risk level, continuous event
        event["end_time_s"] = round(timestamp_s, 2)
        event["end_frame"] = frame_index
        event["frame_count"] += 1

        if confidence is not None:
            previous_confidence = event.get("max_confidence")
            if previous_confidence is None or confidence > previous_confidence:
                event["max_confidence"] = confidence

        if message:
            event["messages"].add(message)

    # Close remaining active events
    for person_id in list(active_events.keys()):
        event = active_events[person_id]
        close_event(
            person_id=person_id,
            end_time_s=event["end_time_s"],
            end_frame=event["end_frame"],
        )

    events.sort(key=lambda item: item["start_time_s"])

    # Re-number events after sorting
    for idx, event in enumerate(events, start=1):
        event["event_id"] = idx

    return events