"""Verify the captured inputs, motion, scores and films of a three-way SR comparison."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path


PROJECT_FSR3 = "b72a8b5fddeb2e52ea20a2c36eb16e0c30b0661b"
ARMS = ("FSR3", "before", "candidate")


def read_json(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_pose_segment(frames, start, end, movement):
    poses = [frame["actual_pose"] for frame in frames[start:end + 1]]
    require(len(poses) == end - start + 1, f"Missing frames in {movement}")
    positions = {tuple(p[key] for key in ("x", "y", "z")) for p in poses}
    angles = {(p["yaw_degrees"], p["pitch_degrees"]) for p in poses}
    if movement == "translation":
        require(len(positions) > 1 and len(angles) == 1, "Invalid translation")
    elif movement == "rotation":
        require(len(positions) == 1 and len(angles) > 1, "Invalid rotation")
    elif movement == "fixed":
        require(len(positions) == len(angles) == 1, "Fixed camera moved")
    else:
        raise ValueError(f"Unrecognized movement {movement}")


def verify_replay_parts(data, receipt, frames, warm):
    parts = receipt.get("assembled_from")
    if parts is None:
        return set()

    require(parts == read_json(data / "joined-inputs.json") and len(parts) == 2, "Missing replay parts")
    offset = 0
    seams = set()
    overlap = None
    for index, part in enumerate(parts):
        folder = data / part["path"]
        raw = read_json(folder / "receipt.json")
        source = raw["result"]["provenance"]
        require(raw["success"] and not source["stale"], "Incomplete replay part")
        for key in ("resolved_revision", "patch_sha256", "effective_settings"):
            require(source[key] == receipt["result"]["provenance"][key], f"Replay changed {key}")
        motion = raw["result"]["action_receipts"][1]["camera_motion"]["frames"]
        count = part["count"]
        require(len(motion) == count + (index == 0), "Missing replay overlap")
        request = read_json(folder / "request.json")
        require(request["actions"][1]["warmup_frames"] == warm + offset, "Wrong replay clock")
        require(read_json(folder / "scope.json")["ticket"] == read_json(data / "scope.json")["ticket"],
                "Replay lost its paired GPU lease")
        if index:
            require(overlap["actual_pose"] == motion[0]["actual_pose"], "Replay overlap camera moved")
            require(math.isclose(overlap["shader_time_seconds"], motion[0]["shader_time_seconds"], abs_tol=2e-5),
                    "Replay overlap clocks differ")
            require(frames[offset - 1]["actual_pose"] == motion[0]["actual_pose"], "Replay split during motion")
            seams.add(offset)
        for i, original in enumerate(motion[:count]):
            frame = frames[offset + i]
            require(frame == dict(original, source_part=part["path"], source_frame_offset=i, frame_offset=offset + i),
                    "Joined frame differs from its raw receipt")
        overlap = motion[-1]
        offset += count
    require(offset == len(frames), "Missing replay frames")
    match = read_json(data / "overlap.json")
    require(max(match["mae"]) < 0.5 and max(match["p99"]) <= 3, "Replay overlap changes the image")
    return seams


def trace_headers(data, receipt, warm, count, ring_size):
    # Each camera replay owns its own GPU trace, including its warmup.
    parts = receipt.get("assembled_from", [{"path": ".", "count": count, "warmup": warm}])
    for part in parts:
        folder = data / part["path"]
        if len(parts) > 1 and part == parts[0] and len(read_json(folder / "request.json")["actions"]) == 2:
            # These earlier fixed-only captures exported the matching warmup ring on the second replay.
            folder = data / parts[1]["path"]
        stage_file, = folder.glob("raw/*/stages.bin")
        stride, remainder = divmod(stage_file.stat().st_size, ring_size)
        require(remainder == 0 and stride >= 16, "Invalid GPU trace size")
        require(part["count"] <= ring_size, "GPU frame stamps overwritten")
        with stage_file.open("rb") as stages:
            for counter in range(part["warmup"], part["warmup"] + part["count"]):
                stages.seek(counter % ring_size * stride)
                yield struct.unpack("<Ieeff", stages.read(16))


def verify_take(root, data, spec, case, take):
    request = read_json(data / "request.json")
    receipt = read_json(data / "receipt.json")
    result = receipt["result"]
    provenance = result["provenance"]
    require(receipt["success"] and not provenance["stale"], "Incomplete capture")
    require(provenance["resolved_revision"] == spec["candidate_full"], "Wrong loaded revision")
    source, = request["sources"]
    patch = root / Path(source["patch"].replace("\\", "/")).name
    require(source["revision"] == provenance["resolved_revision"], "Requested and loaded sources differ")
    require(sha256(patch) == provenance["patch_sha256"], "The loaded comparison patch differs")
    require(request["preset_id"] == case["preset"], "Wrong camera preset")
    settings = {entry["name"]: entry["value"] for entry in provenance["effective_settings"]["settings"]}
    require(settings["SETTING_TEMPORAL_RENDER_SCALE"] == str(case["percent"]), "Wrong input scale")
    require(settings["SETTING_TAA"] == settings["SETTING_TAA_JITTER"] == "true", "Missing jitter")
    require(settings["SETTING_EXPOSURE_MANUAL"] == "true", "Automatic exposure")
    scope = read_json(data / "scope.json")
    require(scope["state"] == "held" and scope["ticket"], "Missing GPU lease")

    motion = request["actions"][1]
    frames = result["action_receipts"][1]["camera_motion"]["frames"]
    warm = motion["warmup_frames"]
    require(warm == take["warmup"] and warm >= spec["warmup_frames"], "Wrong warmup")
    require(len(frames) == take["count"], "Missing captured frames")
    require(len(list(data.glob("raw/*/qa-*.png"))) == len(frames), "Missing raw images")
    seams = verify_replay_parts(data, receipt, frames, warm)
    jitter = []
    stamps = trace_headers(data, receipt, warm, len(frames), spec["ring_frames"])
    for i, (frame, stamp) in enumerate(zip(frames, stamps, strict=True)):
        number, jx, jy, fsr_frame, ev = stamp
        require(frame["frame_offset"] == i, "Sparse motion capture")
        if i:
            previous = frames[i - 1]
            if i not in seams:
                require(frame["rendered_frame_id"] == previous["rendered_frame_id"] + 1, "Skipped frame")
            dt = frame["shader_time_seconds"] - previous["shader_time_seconds"]
            require(math.isclose(dt, 1 / 60, abs_tol=2e-5), "Wrong shader-time step")
        buffer = frame["capture"]["resource"]
        require([buffer["width"], buffer["height"]] == spec["output"], "Wrong output size")
        counter = warm + i
        require(number == fsr_frame == counter, f"FSR3 did not complete frame {counter}")
        require(max(abs(jx), abs(jy)) <= 0.5 and ev == spec["ev"], "Wrong jitter or EV")
        jitter.append((jx, jy))
    return frames, jitter, settings, scope["ticket"]


def verify_reference(root, spec, percent, frames, reference):
    folder = root / reference["path"]
    meta = read_json(folder / "verified.json")
    receipt = read_json(folder / "receipt.json")
    result = receipt["result"]
    actual = result["provenance"]
    settings = {v["name"]: v["value"] for v in actual["effective_settings"]["settings"]}
    require(receipt["success"] and not actual["stale"] and actual["patch_sha256"] == meta["patch"],
            f"Incomplete reference capture in {folder}")
    render_scale = {50: 0.5, 67: 0.666667, 100: 1.0}[percent]
    input_size = [max(1, math.floor(n * render_scale)) for n in spec["output"]]
    require(int(settings["SETTING_TEMPORAL_RENDER_SCALE"]) == percent and meta["output"] == spec["output"]
            and meta["input"] == input_size, "Reference scale differs")
    pose = meta["actual_pose"]
    require(reference["frames"] and all(0 <= i < len(frames) for i in reference["frames"]), "Invalid reference frame")
    observed = result["action_receipts"][1]["camera_motion"]["frames"]
    require(observed, "No frames in reference camera receipt")
    coordinates = ("x", "y", "z", "yaw_degrees", "pitch_degrees")
    for frame in [frames[i] for i in reference["frames"]] + observed:
        require(all(abs(frame["actual_pose"][key] - pose[key]) < 1e-4 for key in coordinates),
                "Reference camera differs from comparison frame")
    counters = meta["rendered_frames"]
    count = spec["reference_samples"]
    require(count > 0 and len(counters) == count and counters == list(range(counters[0], counters[0] + count)),
            "Missing independent reference samples")
    phases = set()
    samples = trace_headers(folder, receipt, counters[0], count, spec["ring_frames"])
    for expected, (number, x, y, _, ev) in zip(counters, samples, strict=True):
        require(number == expected and ev == spec["ev"] and max(abs(x), abs(y)) <= 0.5, "Invalid reference sample")
        phases.add((x, y))
    require(len(phases) == count, "Repeated jitter phase in independent reference")


def verify_case(root, spec, case):
    data = root / case["capture"]
    checked = read_json(data / "checked.json")
    require(checked["fsr"] == spec["fsr"] == PROJECT_FSR3, "Missing project FSR3")
    require(checked["before"] == spec["before"] and checked["candidate"] == spec["candidate"], "Wrong AP arms")
    require(spec["candidate_full"].startswith(spec["candidate"]) and spec["before"] != spec["candidate"], "Duplicate AP arms")
    require(checked["output"] == spec["output"], "Wrong dimensions")
    require(checked["tracks"] == ["slide", "turn"], "Missing take")
    slide, slide_phase, settings, slide_ticket = verify_take(root, data / "slide", spec, case, spec["tracks"]["slide"])
    turn, turn_phase, turn_settings, turn_ticket = verify_take(root, data / "turn", spec, case, spec["tracks"]["turn"])
    require(slide_ticket == turn_ticket, "Incomplete GPU lease across the paired takes")
    require(settings == turn_settings and slide[0]["actual_pose"] == turn[0]["actual_pose"], "Different starting conditions")

    frames = slide + turn
    for reference in case.get("references", []):
        verify_reference(root, spec, case["percent"], frames, reference)
    start_slide = spec["segments"]["slide"][1]
    start_turn = spec["segments"]["turn"][1] - len(slide)
    require(start_slide >= 2 * spec["phase_window"] and start_turn >= 2 * spec["phase_window"], "Short fixed take")
    verify_pose_segment(turn, 0, start_turn - 1, "fixed")
    require(slide[start_slide]["shader_time_seconds"] == turn[start_turn]["shader_time_seconds"], "Different motion clocks")
    slide_phases = slide_phase[start_slide:spec["segments"]["slide"][2] + 1]
    turn_phases = turn_phase[start_turn:spec["segments"]["turn"][2] - len(slide) + 1]
    require(slide_phases == turn_phases, "Different motion jitter sequences")

    measured = read_json(data / "score.json")["conditions"]
    projected = read_json(data / "projected-score.json")["conditions"]
    regions = set(case["regions"])
    expected_regions = set(spec["regions_by_preset"][case["preset"]])
    require(regions and regions == expected_regions == set(measured) == set(projected), "Missing background or silhouette region")
    for name, (movement, start, end) in spec["segments"].items():
        verify_pose_segment(frames, start, end, movement)
        for background in case["regions"]:
            scores = measured[background][name]
            require(scores["pixel_frames"] > 0, f"Empty sample for {background} / {name}")
            reference = projected[background][name]
            require(reference["pixel_frames"] > 0, f"No multi-phase reference for {background} / {name}")
            for arm in ARMS:
                color = reference["arms"][arm]["rgb_mae_codes"]
                step = scores["arms"][arm]["registered_luma_step_codes"]
                require(all(x is not None and math.isfinite(x) for x in (color, step)), f"No result for {arm} / {background} / {name}")

    film = root / case["film"]
    export = read_json(film.with_suffix(".json"))
    require(export["frames"] == len(frames) and export["hz"] == 60 and export["rgb_lossless"], "Bad film export")
    require(sha256(film) == export["sha256"], "Video changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    spec = read_json(args.run / "matrix.json")
    require(spec["presets"] and spec["scales"] and spec["phase_window"] > 0, "Missing requested conditions")
    required_segments = {"still", "slide", "slide_stop", "turn", "turn_stop"}
    require(set(spec["segments"]) == required_segments, "Missing motion or fixed segment")
    expected = {(preset, scale) for preset in spec["presets"] for scale in spec["scales"]}
    actual = {(case["preset"], case["percent"]) for case in spec["cases"]}
    require(actual == expected and len(actual) == len(spec["cases"]), "Missing or repeated preset / scale")
    for case in spec["cases"]:
        try:
            verify_case(args.run, spec, case)
        except (ValueError, OSError, KeyError, IndexError) as error:
            parser.exit(1, f'{case["capture"]}: {error}\n')
    print(f"{len(actual)} same-input comparisons verified.")


if __name__ == "__main__":
    main()
