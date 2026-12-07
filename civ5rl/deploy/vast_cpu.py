"""Project CPU admission around the stock Vast skill's rental lifecycle."""

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path


# UN M49 Europe and continental North America, plus Cyprus (EU) and Kosovo.
VAST_COUNTRIES = (
    "AD AL AT AX BA BE BG BY CH CY CZ DE DK EE ES FI FO FR GB GG GI GR HR HU IE IM IS "
    "IT JE LI LT LU LV MC MD ME MK MT NL NO PL PT RO RS RU SE SI SJ SK SM UA VA XK "
    "AG AI AW BB BL BM BQ BS BZ CA CR CU CW DM DO GD GL GP GT HN HT JM KN KY LC "
    "MF MQ MS MX NI PA PM PR SV SX TC TT US VC VG VI"
).split()


# Project defaults for the RTX 5090 training profile. Later CLI options take precedence.
RTX_5090_DEFAULTS = (
    "--max-price", "0.70",
    "--disk-gb", "80",
    "--min-inet-down-mbps", "400",
    "--general-min-mbps", "200",
    "--general-fail-ratio", "0.20",
    "--hf-min-mbps", "200",
    "--parallel", "2",
)


def normalize_cpu(name):
    name = name.lower().replace("™", "").replace("®", "")
    name = re.sub(r"\b(?:amd|intel|processor)\b|\b\d+(?:st|nd|rd|th) gen\b|\b\d+[- ]cores?\b", "", name)
    name = name.replace("ryzen threadripper", "threadripper")
    return " ".join(name.split())


def cpu_ratings(processors):
    ratings = {}
    for item in processors:
        name, score = normalize_cpu(item["name"]), item["single_thread"]
        if name in ratings or (score is not None and (type(score) is not int or score <= 0)):
            raise ValueError(f"Invalid/duplicate CPU rating: {item['name']}")
        ratings[name] = score
    return ratings


def admit_offers(offers, ratings, minimum):
    unknown = sorted({offer.get("cpu_name", "") for offer in offers
                      if normalize_cpu(offer.get("cpu_name", "")) not in ratings})
    if unknown:
        raise ValueError("PassMark Single Thread lookup required before selection: " + "; ".join(unknown))
    result = []
    for offer in offers:
        if ratings[normalize_cpu(offer["cpu_name"])] is None:
            continue  # Explicitly researched but unverified model; never borrow another CPU's score.
        score = float(offer.get("cpu_cores_effective") or 0) * 100 * ratings[normalize_cpu(offer["cpu_name"])] / 2067
        if math.isfinite(score) and score >= minimum:
            result.append(offer)
    return result


def offer_cpu_score(offer, ratings):
    return float(offer.get("cpu_cores_effective") or 0) * 100 * ratings[normalize_cpu(offer["cpu_name"])] / 2067


def offer_single_thread(offer, ratings):
    return ratings[normalize_cpu(offer["cpu_name"])]


def rent(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cpu-score-min", type=float)
    parser.add_argument("--min-vram-gib", type=float)
    parser.add_argument("--sort-by", choices=("price", "cpu-score", "single-thread"), default="single-thread")
    parser.add_argument("--manager-script", type=Path,
                        default=Path.home() / ".codex/skills/vastai-instance-manager/scripts/vastai_instance.py")
    args, stock_args = parser.parse_known_args(argv)
    stock_args = ["--countries", ",".join(VAST_COUNTRIES), *stock_args]
    sort_by = args.sort_by
    if args.cpu_score_min is not None and (not math.isfinite(args.cpu_score_min) or args.cpu_score_min <= 0):
        parser.error("--cpu-score-min must be finite and positive")
    if args.min_vram_gib is not None and (not math.isfinite(args.min_vram_gib) or args.min_vram_gib <= 0):
        parser.error("--min-vram-gib must be finite and positive")
    spec = importlib.util.spec_from_file_location("civ5rl_vast_manager", args.manager_script)
    manager = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = manager
    spec.loader.exec_module(manager)
    profile = manager.parser().parse_args(["create", *stock_args]).profile
    if profile == "5090":
        stock_args = [*RTX_5090_DEFAULTS, *stock_args]
    use_ratings = args.cpu_score_min is not None or sort_by != "price"
    if use_ratings or args.min_vram_gib is not None:
        document = Path(__file__).resolve().parents[2] / "configs/vast-cpu-ratings.json"
        data = json.loads(document.read_text(encoding="utf-8")) if use_ratings else {}
        preferred = data.get("preferred_machine_id")
        if sort_by == "single-thread" and preferred is not None:
            stock_args = ["--preferred-machine-id", str(preferred), *stock_args]
        config = manager.config_from_args(manager.parser().parse_args(["create", *stock_args]))
        select = manager.select_candidates

        def filtered(offers, banned):
            affordable = [o for o in select(offers, banned) if manager.price_allowed(o.get("dph_total"), config)]
            if args.min_vram_gib is not None:
                affordable = [o for o in affordable if float(o.get("gpu_ram") or 0) >= args.min_vram_gib * 1024]
            if not use_ratings:
                return affordable
            try:
                ratings = cpu_ratings(data["processors"])
                admitted = admit_offers(affordable, ratings, args.cpu_score_min or 0)
                if sort_by != "price":
                    rating = offer_single_thread if sort_by == "single-thread" else offer_cpu_score
                    admitted.sort(key=lambda o: (-rating(o, ratings), float(o["dph_total"]), int(o["machine_id"])))
                    for offer in admitted[:2]:
                        print(f"[cpu-order] machine={offer['machine_id']} cpu={offer['cpu_name']} "
                              f"single_thread={offer_single_thread(offer, ratings)} "
                              f"effective={offer['cpu_cores_effective']} score={offer_cpu_score(offer, ratings):.1f} "
                              f"price={offer['dph_total']}", flush=True)
                return admitted
            except ValueError as error:
                raise manager.MarketError(str(error)) from error

        manager.select_candidates = filtered
    return manager.main(["create", *stock_args])
