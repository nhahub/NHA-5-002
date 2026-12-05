from collections import defaultdict
from statistics import median
from datetime import date, datetime, timedelta
from statistics import mean
try:
    from ..core.config import settings
except ImportError:  # supports running the source agent as a standalone app
    from app.core.config import settings

DEFAULT_MODEL = {
    "effective_focus_duration_mins": 45,
    "procrastination_patterns": [],
    "task_delay_factor": 1.0,
    "learning_rate_velocity": 0.5,
    "current_system_mode": "NORMAL",
}
ROUTES = {
    "GENERATE_DIAGNOSTIC_EXAM": "Assessment Agent",
    "INITIATE_REMEDIAL_SESSION": "AI Tutor Agent",
    "PREEMPTIVE_SCHEDULE_RESTRUCTURE": "Personal Planning Agent",
    "TRIGGER_ACCOUNTABILITY_CHECKIN": "Goal & Life Coach Agent",
}

def _shortfall(event: dict) -> float:
    if event["type"] == "block_missed":
        return 1.0
    planned = event.get("planned_mins") or 0
    actual = event.get("actual_focus_mins") or 0
    return max(0.0, min(1.0, 1 - actual / planned)) if planned else 0.0

def _reflection_risk(event: dict) -> float:
    """Convert explicit coach signals into a bounded friction signal."""
    direct = event.get("procrastination_risk")
    if isinstance(direct, (int, float)):
        return max(0.0, min(1.0, float(direct)))
    candidates = []
    energy = event.get("energy")
    if isinstance(energy, (int, float)):
        candidates.append(max(0.0, min(1.0, (3.0 - float(energy)) / 2.0)))
    if event.get("avoidance_signals"):
        candidates.append(min(0.8, 0.35 + 0.15 * len(event["avoidance_signals"])))
    if event.get("burnout_signals"):
        candidates.append(min(0.9, 0.45 + 0.15 * len(event["burnout_signals"])))
    level = str(event.get("burnout_risk") or "").lower()
    if level in {"high", "medium", "low"}:
        candidates.append({"high": 0.85, "medium": 0.55, "low": 0.1}[level])
    return max(candidates, default=0.0)

def observe(events: list[dict]) -> dict:
    events = sorted(events, key=lambda e: e["timestamp"])
    blocks = [e for e in events if e["type"] in {"block_completed", "block_cut_short", "block_missed"}]
    tasks = [e for e in events if e["type"] == "task_completed"]
    quizzes = [e for e in events if e["type"] == "quiz_result"]
    reflections = [e for e in events if e["type"] == "reflection"]
    focus = [e["actual_focus_mins"] for e in blocks if e["type"] != "block_missed" and e.get("actual_focus_mins") is not None]
    cut_short = [e for e in blocks if e["type"] == "block_cut_short"]
    completion_ratios = [
        max(0.0, min(1.0, float(e["actual_focus_mins"]) / float(e["planned_mins"])))
        for e in blocks
        if e["type"] != "block_missed"
        and e.get("actual_focus_mins") is not None
        and e.get("planned_mins")
    ]
    focus_hours = defaultdict(list)
    for event in blocks:
        if event.get("type") == "block_missed" or event.get("actual_focus_mins") is None:
            continue
        try:
            from zoneinfo import ZoneInfo
            hour = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).astimezone(ZoneInfo("Africa/Cairo")).hour
            focus_hours[hour].append(float(event["actual_focus_mins"]))
        except (KeyError, ValueError, TypeError):
            continue
    delays = [e["actual_mins"] / e["planned_mins"] for e in tasks if e.get("actual_mins") and e.get("planned_mins")]
    scores, failed = defaultdict(list), {}
    for q in quizzes:
        concept_scores = q.get("concept_scores") or {}
        reported_gaps = set(q.get("failed_concepts") or [])
        if concept_scores:
            for concept, score in concept_scores.items():
                if concept and isinstance(score, (int, float)):
                    scores[concept].append(float(score))
                    if score < settings.mastery_threshold or concept in reported_gaps:
                        failed[concept] = [concept]
                    else:
                        failed[concept] = []
        elif q.get("topic") and q.get("score_pct") is not None:
            scores[q["topic"]].append(q["score_pct"])
            failed[q["topic"]] = q.get("failed_concepts") or []
    energies = [r["energy"] for r in reflections if r.get("energy") is not None]
    reflection_risks = [_reflection_risk(r) for r in reflections]
    return {
        "events": events,
        "focus_samples": focus,
        "cut_short_blocks": len(cut_short),
        "focus_completion_ratios": completion_ratios,
        "focus_hours": dict(focus_hours),
        "delay_ratios": delays,
        "missed_blocks": sum(e["type"] == "block_missed" for e in blocks),
        "total_blocks": len(blocks),
        "shortfall_ratios": [_shortfall(e) for e in blocks],
        "scores": dict(scores),
        "failed_concepts": failed,
        "avg_energy": round(mean(energies), 2) if energies else None,
        "reflection_risks": reflection_risks,
        "tutor_completed_topics": list(dict.fromkeys(
            e["topic"] for e in events if e["type"] == "topic_completed" and e.get("topic")
        )),
    }

def analyze_patterns(events: list[dict]) -> list[str]:
    by_day, by_topic = defaultdict(list), defaultdict(list)
    for e in events:
        if e["type"] not in {"block_completed", "block_cut_short", "block_missed"}:
            continue
        value = _shortfall(e)
        by_day[e.get("day_type") or "normal"].append(value)
        if e.get("topic"):
            by_topic[e["topic"]].append(value)
    patterns = []
    if len(by_day.get("heavy_lecture", [])) >= 2 and mean(by_day["heavy_lecture"]) >= 0.4:
        patterns.append("Heavy lecture days")
    for topic, values in by_topic.items():
        if len(values) >= 2 and mean(values) >= 0.4:
            patterns.append(f"Difficult topic: {topic}")
    return patterns[:5]

def predict(events: list[dict]) -> dict:
    days = defaultdict(lambda: {"signals": [], "type": None})
    for e in events:
        day = e["timestamp"][:10]
        if e["type"] == "reflection":
            friction = _reflection_risk(e)
            if friction > 0:
                days[day]["signals"].append(friction)
        elif e["type"] in {"block_completed", "block_cut_short", "block_missed"}:
            days[day]["signals"].append(_shortfall(e))
            days[day]["type"] = e.get("day_type")
    daily = {d: round(mean(v["signals"]), 2) for d, v in sorted(days.items()) if v["signals"]}
    # Consecutive means adjacent calendar days, not merely adjacent observed days.
    consecutive = 0
    if daily:
        observed_dates = sorted(date.fromisoformat(day) for day in daily)
        expected_day = observed_dates[-1]
        for observed_day in reversed(observed_dates):
            if observed_day != expected_day:
                break
            if daily[observed_day.isoformat()] < settings.risk_alert_threshold:
                break
            consecutive += 1
            expected_day = observed_day - timedelta(days=1)
    risk_by_type = defaultdict(list)
    for day, values in days.items():
        if day in daily:
            risk_by_type[values["type"] or "normal"].append(daily[day])
    overall = mean(daily.values()) if daily else 0.0
    predictions = []
    for e in events:
        if e["type"] != "upcoming_load":
            continue
        workload_hours = (e.get("lecture_hours") or 0) + (e.get("study_hours") or 0)
        kind = "heavy_lecture" if workload_hours >= settings.heavy_lecture_hours else "light"
        # Do not claim a personalized forecast from one anomalous day. Require
        # two observed days of a matching workload type or two days overall.
        if len(risk_by_type[kind]) >= 2:
            expected = mean(risk_by_type[kind])
        elif len(daily) >= 2:
            expected = overall
        else:
            continue
        if e.get("exam"):
            expected = min(1.0, expected + 0.1)
        capacity = e.get("study_capacity_hours")
        if capacity and (e.get("study_hours") or 0) > capacity:
            overflow = (e["study_hours"] - capacity) / capacity
            expected = max(expected, min(0.95, 0.65 + 0.2 * overflow))
        if expected >= settings.risk_alert_threshold:
            reason = f"{float(e.get('lecture_hours') or 0):.1f}h fixed commitments, {float(e.get('study_hours') or 0):.1f}h planned study"
            if capacity and (e.get("study_hours") or 0) > capacity:
                reason += f" exceeds your {capacity:.1f}h daily study capacity"
            if e.get("exam"):
                reason += f"; exam/deadline: {e['exam']}"
            predictions.append({"date": e["timestamp"][:10], "expected_risk": round(expected, 2), "reason": reason})
    return {"daily_risk": daily, "risk_score": round(list(daily.values())[-1], 2) if daily else 0.0, "consecutive_risk_days": consecutive, "predictions": predictions}

def adapt(model: dict, metrics: dict, risk: dict, profile_metrics: dict | None = None,
          recent_metrics: dict | None = None) -> tuple[dict, int]:
    m = {**DEFAULT_MODEL, **model}
    a = settings.ema_alpha
    profile = profile_metrics or metrics
    recent = recent_metrics or metrics
    current_focus = int(m.get("effective_focus_duration_mins", 45))
    focus_target = current_focus
    if len(metrics["focus_samples"]) >= 3:
        focus_target = round(median(metrics["focus_samples"]))
    elif metrics["focus_samples"]:
        focus_target = round(a * mean(metrics["focus_samples"]) + (1-a) * current_focus)
    shortfalls = recent.get("shortfall_ratios", [])
    if recent.get("total_blocks", 0) >= 3 and shortfalls:
        avg_shortfall = mean(shortfalls)
        if avg_shortfall >= 0.4:
            focus_target = min(focus_target, current_focus - 5)
        elif avg_shortfall <= 0.1 and recent.get("total_blocks", 0) >= 5:
            focus_target = max(focus_target, current_focus + 5)
    # Limit a single event's effect; sustained evidence can still move focus
    # blocks from 45 toward 20 minutes over successive observations.
    m["effective_focus_duration_mins"] = max(15, min(60, max(current_focus - 5, min(current_focus + 5, focus_target))))
    learned_focus = int(m["effective_focus_duration_mins"])
    m["recommended_focus_range_mins"] = {
        "min": max(15, learned_focus - 5),
        "ideal": learned_focus,
        "max": min(60, learned_focus + 10),
    }
    if metrics["focus_completion_ratios"]:
        m["avg_focus_completion_ratio"] = round(mean(metrics["focus_completion_ratios"]), 2)
    hours = profile.get("focus_hours", {})
    if sum(len(samples) for samples in hours.values()) >= 3 and hours:
        best_hour, _ = max(hours.items(), key=lambda item: (mean(item[1]), len(item[1])))
        m["peak_productivity_window"] = f"{best_hour:02d}:00-{(best_hour + 1) % 24:02d}:00"
    if metrics["delay_ratios"]:
        m["task_delay_factor"] = round(a * mean(metrics["delay_ratios"]) + (1-a) * m["task_delay_factor"], 2)
    # A single score measures current mastery, not learning velocity. Only
    # update velocity when at least two attempts exist for a topic.
    if profile["scores"]:
        gains = [(scores[-1] - scores[0]) / (len(scores) - 1) / 100
                 for scores in profile["scores"].values() if len(scores) >= 2]
        if gains:
            # 0.5 is neutral; positive/negative score movement shifts the
            # bounded velocity estimate up/down from that neutral baseline.
            observed_velocity = max(0.0, min(1.0, 0.5 + mean(gains)))
            m["learning_rate_velocity"] = round(
                a * observed_velocity + (1 - a) * m["learning_rate_velocity"], 2
            )
    weak = [t for t, scores in profile["scores"].items() if scores[-1] < settings.mastery_threshold]
    if risk["predictions"] or risk["consecutive_risk_days"] >= settings.alert_consecutive_days:
        m["current_system_mode"] = "PREEMPTIVE_RESTRUCTURE"
    elif weak:
        m["current_system_mode"] = "REMEDIAL_FOCUS"
    elif risk["risk_score"] >= 0.4:
        m["current_system_mode"] = "MONITOR"
    else:
        m["current_system_mode"] = "NORMAL"
    block = max(15, min(45, round(m["effective_focus_duration_mins"] / 5) * 5))
    return m, block

def create_commands(metrics: dict, risk: dict) -> list[dict]:
    commands = []
    for topic in dict.fromkeys(metrics["tutor_completed_topics"]):
        commands.append(("GENERATE_DIAGNOSTIC_EXAM", f"Tutor completed topic '{topic}'"))
    for topic, scores in metrics["scores"].items():
        if scores[-1] < settings.mastery_threshold and not metrics["failed_concepts"].get(topic):
            commands.append(("GENERATE_DIAGNOSTIC_EXAM", f"Mastery of '{topic}' is {scores[-1]}%"))
    for topic, concepts in metrics["failed_concepts"].items():
        if concepts:
            commands.append(("INITIATE_REMEDIAL_SESSION", f"Failed concepts in '{topic}': {', '.join(concepts)}"))
    if risk["predictions"]:
        dates = ", ".join(p["date"] for p in risk["predictions"])
        commands.append(("PREEMPTIVE_SCHEDULE_RESTRUCTURE", f"High-risk upcoming days: {dates}"))
    if risk["consecutive_risk_days"] >= settings.alert_consecutive_days:
        commands.append(("TRIGGER_ACCOUNTABILITY_CHECKIN", f"Risk exceeded {settings.risk_alert_threshold} for {risk['consecutive_risk_days']} consecutive days"))
    return [{"command": cmd, "target_agent": ROUTES[cmd], "reason": reason, "context": reason, "status": "PENDING"} for cmd, reason in commands]
