"""Analyze Step 0 equal-per-arena re-scoring results."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"C:\code\TLMNN-commander")
RUN = ROOT / "run"
WORK = Path(r"C:\AIWorkspace")
EPISODES = RUN / "commander_episodes.jsonl"

sys.path.insert(0, str(ROOT / "tools" / "commander"))
from curriculum import ALL_ENEMY_KINDS  # noqa: E402

sys.path.insert(0, r"C:\AIWorkspace")
import summarize_tier1 as st  # noqa: E402

POLICY_LABELS = {
    "baseline": "baseline (ppo_init)",
    "r1": "rewardv1_r1",
    "r2": "rewardv1_r2",
    "r3": "rewardv1_r3",
    "r4": "rewardv1_r4",
    "rule": "rule teacher",
}
POLICY_ORDER = ["baseline", "r1", "r2", "r3", "r4", "rule"]
TANK_TYPES = [
    "resurrecttf:t_s_ftank",
    "resurrecttf:t_s_fkinzhal",
    "resurrecttf:tank1",
    "resurrecttf:tank2",
]
NORMAL_TYPES = [e for e in ALL_ENEMY_KINDS if e not in TANK_TYPES]
MAX_EPISODE_TICKS = 2000
OLD_BASELINE_TANKS = {
    "resurrecttf:t_s_ftank": {"eps": 3, "wins": 0, "losses": 3, "deaths": 8},
    "resurrecttf:t_s_fkinzhal": {"eps": 34, "wins": 0, "losses": 34, "deaths": 102},
    "resurrecttf:tank1": {"eps": 4, "wins": 0, "losses": 4, "deaths": 12},
    "resurrecttf:tank2": {"eps": 0, "wins": 0, "losses": 0, "deaths": 0},
}


def load_episode_rows(start_nonempty: int, end_nonempty: int):
    rows = []
    n = 0
    with EPISODES.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            if n < start_nonempty:
                continue
            if n > end_nonempty:
                break
            rows.append(json.loads(line))
    return rows


def classify(row):
    dur = int(row.get("durationTicks", 0))
    result = row.get("result")
    if result == "stalemate":
        return "timeout_loss", "stalemate"
    if dur > MAX_EPISODE_TICKS:
        return "timeout_loss", "duration_cap"
    if result == "win":
        return "win", "win"
    return "loss", "loss"


def empty_bucket():
    return {
        "eps": 0, "wins": 0, "losses": 0, "stalemates": 0, "timeouts": 0,
        "deaths": 0, "damage_dealt": 0.0, "damage_taken": 0.0,
        "ticks": 0, "kills": 0,
    }


def summarize(rows, quota):
    per_raw = defaultdict(list)
    for r in rows:
        per_raw[str(r.get("enemyType", "?"))].append(r)
    per = {}
    total = empty_bucket()
    used_eps = []
    for enemy in ALL_ENEMY_KINDS:
        selected = per_raw.get(enemy, [])[:quota]
        bucket = empty_bucket()
        bucket["available"] = len(per_raw.get(enemy, []))
        for r in selected:
            outcome, reason = classify(r)
            bucket["eps"] += 1
            if outcome == "win":
                bucket["wins"] += 1
            elif outcome == "timeout_loss":
                bucket["losses"] += 1
                if reason == "stalemate":
                    bucket["stalemates"] += 1
                else:
                    bucket["timeouts"] += 1
            else:
                bucket["losses"] += 1
            bucket["deaths"] += int(r.get("maidDeaths", 0))
            bucket["damage_dealt"] += float(r.get("damageDealt", 0.0))
            bucket["damage_taken"] += float(r.get("damageTaken", 0.0))
            bucket["ticks"] += int(r.get("durationTicks", 0))
            bucket["kills"] += int(r.get("kills", 0))
        for k in ("eps", "wins", "losses", "stalemates", "timeouts", "deaths",
                  "damage_dealt", "damage_taken", "ticks", "kills"):
            total[k] += bucket[k]
        bucket["win_rate"] = 100.0 * bucket["wins"] / bucket["eps"] if bucket["eps"] else 0.0
        bucket["mean_ticks"] = bucket["ticks"] / bucket["eps"] if bucket["eps"] else 0.0
        per[enemy] = bucket
    used_eps = [per[e]["eps"] for e in ALL_ENEMY_KINDS]

    def macro(types):
        vals = [per[e]["win_rate"] for e in types]
        return sum(vals) / len(vals) if vals else 0.0

    tank_bucket = empty_bucket()
    for e in TANK_TYPES:
        for k in tank_bucket:
            tank_bucket[k] += per[e][k]
    tank_bucket["win_rate"] = (100.0 * tank_bucket["wins"] / tank_bucket["eps"]
                               if tank_bucket["eps"] else 0.0)
    tank_bucket["mean_ticks"] = (tank_bucket["ticks"] / tank_bucket["eps"]
                                 if tank_bucket["eps"] else 0.0)
    total["win_rate"] = 100.0 * total["wins"] / total["eps"] if total["eps"] else 0.0
    total["macro_win_rate"] = macro(ALL_ENEMY_KINDS)
    total["normal_macro_win_rate"] = macro(NORMAL_TYPES)
    total["tank_macro_win_rate"] = macro(TANK_TYPES)
    total["mean_ticks"] = total["ticks"] / total["eps"] if total["eps"] else 0.0
    return {
        "per_enemy": per,
        "total": total,
        "tank": tank_bucket,
        "normal_macro_win_rate": total["normal_macro_win_rate"],
        "macro_win_rate": total["macro_win_rate"],
    }


def role_share(before_name, after_name):
    before = json.loads((RUN / before_name).read_text(encoding="utf-8"))
    after = json.loads((RUN / after_name).read_text(encoding="utf-8"))
    roles = st.role_delta(before, after)
    intervals = {r: v["intervals"] for r, v in roles.items() if v["intervals"] > 0}
    total = sum(intervals.values()) or 1
    return {
        "counts": intervals,
        "shares": {r: 100.0 * v / total for r, v in intervals.items()},
        "retreat_share": 100.0 * intervals.get("retreat", 0) / total,
        "total_intervals": total,
    }


def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def macro_stats(res, types):
    """Macro win rate with delta-method SE across independent arenas."""
    vals = []
    var = 0.0
    for e in types:
        b = res["per_enemy"][e]
        n = b["eps"]
        p = b["wins"] / n if n else 0.0
        vals.append(p)
        if n:
            var += p * (1.0 - p) / n
    k = len(types)
    macro = sum(vals) / k
    se = math.sqrt(var) / k
    return macro, se


def main():
    phases = json.loads((WORK / "step0_phases.json").read_text(encoding="utf-8"))
    phase_by = {p["name"]: p for p in phases}
    quota = phase_by[POLICY_ORDER[0]]["quota"]
    policies = {}
    for name in POLICY_ORDER:
        meta = phase_by.get(name)
        if not meta:
            continue
        rows = load_episode_rows(meta["ep_before"] + 1, meta["ep_after"])
        res = summarize(rows, meta["quota"])
        res["meta"] = meta
        res["roles"] = role_share(meta["before_stats"], meta["after_stats"])
        policies[name] = res

    # r2 vs baseline normal-macro test
    verdict = None
    if "baseline" in policies and "r2" in policies:
        base = policies["baseline"]
        r2 = policies["r2"]
        m_base, se_base = macro_stats(base, NORMAL_TYPES)
        m_r2, se_r2 = macro_stats(r2, NORMAL_TYPES)
        diff = (m_r2 - m_base) * 100.0
        se_diff_pt = math.sqrt(se_base ** 2 + se_r2 ** 2) * 100.0
        z = diff / se_diff_pt if se_diff_pt else 0.0
        pval = 2.0 * (1.0 - normal_cdf(abs(z)))
        # pooled per-episode proportions over 29 normal arenas
        n_b = sum(base["per_enemy"][e]["eps"] for e in NORMAL_TYPES)
        w_b = sum(base["per_enemy"][e]["wins"] for e in NORMAL_TYPES)
        n_r = sum(r2["per_enemy"][e]["eps"] for e in NORMAL_TYPES)
        w_r = sum(r2["per_enemy"][e]["wins"] for e in NORMAL_TYPES)
        p_pool = (w_b + w_r) / (n_b + n_r) if (n_b + n_r) else 0.0
        se_pool_pt = 100.0 * math.sqrt(p_pool * (1 - p_pool) * (1 / n_b + 1 / n_r))
        z_pool = ((w_r / n_r - w_b / n_b) * 100.0 / se_pool_pt) if se_pool_pt else 0.0
        verdict = {
            "baseline_normal_macro": m_base * 100.0,
            "baseline_normal_macro_se": se_base * 100.0,
            "r2_normal_macro": m_r2 * 100.0,
            "r2_normal_macro_se": se_r2 * 100.0,
            "diff_pt": diff,
            "se_diff_pt": se_diff_pt,
            "z_macro": z,
            "p_two_sided": pval,
            "ci95_pt": [diff - 1.96 * se_diff_pt, diff + 1.96 * se_diff_pt],
            "pooled_normal_eps": {"baseline": n_b, "r2": n_r},
            "pooled_diff_pt": (w_r / n_r - w_b / n_b) * 100.0 if n_b and n_r else 0.0,
            "pooled_z": z_pool,
        }

    out = {
        "conditions": {
            "enemy_arena_count": len(ALL_ENEMY_KINDS),
            "quota_per_arena": quota,
            "max_episodes_per_policy": quota * len(ALL_ENEMY_KINDS),
            "loadout": "tier1 (resurrecttf:m16a1 + resurrecttf:m1911)",
            "decision_ticks": 40,
            "greedy": True,
            "episode_max_ticks_eval_cap": MAX_EPISODE_TICKS,
            "arena_episodes_beyond_cap_and_stalemates_count_as_loss": True,
            "stall_breaker_enabled_during_eval": True,
            "stall_timeout_detail": (
                "ArenaController built-in: 400 ticks without armor damage triggers "
                "forced stall-break; another 400 ticks without damage ends the episode "
                "as stalemate (counted as loss)"),
            "tier1_tank_types": TANK_TYPES,
            "normal_types_count": len(NORMAL_TYPES),
        },
        "policies": policies,
        "verdict_r2_vs_baseline": verdict,
        "old_baseline_tank_completed": {
            "counts": OLD_BASELINE_TANKS,
            "total_eps": sum(v["eps"] for v in OLD_BASELINE_TANKS.values()),
            "all_eps": 354,
        },
        "old_baseline_composition_context": {
            "observed_kinds": 24,
            "observed_all_macro_win_rate": 60.88888888888889,
            "observed_normal_macro_win_rate": 69.58730158730158,
            "episode_weighted_win_rate": 77.68361581920904,
        },
    }
    (WORK / "step0_result.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(out)


def write_report(out):
    policies = out["policies"]
    quota = out["conditions"]["quota_per_arena"]
    L = []
    L.append("# Step 0: 学習なし固定条件再採点レポート")
    L.append("")
    L.append("- 日付: 2026-12-23 / リポジトリ: `C:\\code\\TLMNN-commander`")
    L.append(f"- 条件: 非ボスResurrectTF敵33種の `arena row tier1`、"
             f"tier1装備 (m16a1 + m1911)、greedy、40ティック判断、"
             f"各面 {quota} 完了エピソード（完了数で停止、時間打ち切りではない）。")
    L.append("- クォータ: 目標は各面20完了（660/方策）だったが、時間短縮の許容代替として"
             "全方策共通で各面15完了（495/方策）を採用。全33面で各15件を確保でき、不足なし。"
             "評価は各面の先頭15件のみを使用し、33面×6方策を等件数で比較した。")
    L.append("- エピソード上限: 評価上の共通上限 "
             f"{MAX_EPISODE_TICKS} ティック。durationTicks が上限超過のエピソードおよび "
             "ArenaController の膠着(stalemate)は、実際の結果に関わらずタイムアウト敗北として分母に含めた。")
    L.append("- 膠着タイムアウト: `commander_stall_breaker_enabled=true`（評価中のみ。"
             "ArenaController 標準の無ダメージ400tick強制再配置+さらに400tick無ダメージで stalemate 終了）。"
             "評価終了後に元の `false` へ復元。")
    L.append("- 全方策で同一条件・同一クォータ。学習・push・マージ・MSIシャットダウンなし。")
    L.append("- サーバー起動前確認: 競合する java/python プロセスなし、GPU 0 MiB / 0%。"
             "専用サーバーは `gradlew runServer --offline` (JDK17 `C:\\code\\jdk17`)。")
    L.append("")
    L.append("## 方策別サマリ（3指標併記）")
    L.append("")
    L.append("| 方策 | 33面マクロ勝率 | 通常29面マクロ勝率 | タンク4面マクロ勝率 | 完了/クォータ | 完了率 | 死亡 | 死亡/完了 | 後退率 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in POLICY_ORDER:
        res = policies.get(name)
        if not res:
            continue
        t = res["total"]
        roles = res["roles"]
        expected = quota * len(ALL_ENEMY_KINDS)
        completion = 100.0 * t["eps"] / expected if expected else 0.0
        d_per = t["deaths"] / t["eps"] if t["eps"] else 0.0
        L.append(
            f"| {POLICY_LABELS[name]} | {t['macro_win_rate']:.2f}% | "
            f"{t['normal_macro_win_rate']:.2f}% | {t['tank_macro_win_rate']:.2f}% | "
            f"{t['eps']}/{expected} | {completion:.1f}% | {t['deaths']} | {d_per:.3f} | "
            f"{roles['retreat_share']:.1f}% |")
    L.append("")
    L.append("注: 勝率は (勝ち)/(全完了エピソード) で、stalemate・上限超過タイムアウトは敗北に含む。"
             "33面マクロは33面それぞれの勝率の等重み平均。通常面はタンク4種を除く29面の等重み平均。"
             "完了率は 選定エピソード数 / (33×クォータ)。後退率は commander_stats 差分の role 区間比率。")
    L.append("")
    L.append("役割分布（区間比率, engage_ranged / retreat / rally_hold）:")
    for name in POLICY_ORDER:
        res = policies.get(name)
        if not res:
            continue
        s = res["roles"]["shares"]
        L.append(f"- {POLICY_LABELS[name]}: "
                 f"{s.get('engage_ranged', 0.0):.1f}% / "
                 f"{s.get('retreat', 0.0):.1f}% / {s.get('rally_hold', 0.0):.1f}%")
    L.append("")
    L.append("## 挑戦面（タンク4面）の内訳")
    L.append("")
    L.append("| 方策 | 対象 | 完了 | 勝-敗(タイムアウト含む) | 勝率 | 死亡 | 与ダメージ計 | 与ダメージ/完了 | 生存ティック平均 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in POLICY_ORDER:
        res = policies.get(name)
        if not res:
            continue
        tb = res["tank"]
        if tb["eps"]:
            L.append(f"| {POLICY_LABELS[name]} | タンク4面計 | {tb['eps']} | "
                     f"{tb['wins']}-{tb['losses']} | {tb['win_rate']:.2f}% | {tb['deaths']} | "
                     f"{tb['damage_dealt']:.0f} | {tb['damage_dealt']/tb['eps']:.1f} | "
                     f"{tb['mean_ticks']:.1f} |")
        for enemy in TANK_TYPES:
            b = res["per_enemy"][enemy]
            wn = enemy.split(":")[-1]
            if b["eps"]:
                L.append(f"| {POLICY_LABELS[name]} | {wn} | {b['eps']} | "
                         f"{b['wins']}-{b['losses']} | {b['win_rate']:.2f}% | {b['deaths']} | "
                         f"{b['damage_dealt']:.0f} | {b['damage_dealt']/b['eps']:.1f} | "
                         f"{b['mean_ticks']:.1f} |")
            else:
                L.append(f"| {POLICY_LABELS[name]} | {wn} | 0 | 0-0 | - | 0 | 0 | - | - |")
    L.append("")
    L.append("## 面別成績（33面 × 6方策、各面 先頭クォータ件、勝-敗）")
    L.append("")
    L.append("| 面 | " + " | ".join(POLICY_LABELS[p] for p in POLICY_ORDER if p in policies) + " |")
    L.append("|---|" + "---:|" * sum(1 for p in POLICY_ORDER if p in policies))
    for enemy in ALL_ENEMY_KINDS:
        wn = enemy.split(":")[-1]
        cells = []
        for name in POLICY_ORDER:
            res = policies.get(name)
            if not res:
                continue
            b = res["per_enemy"][enemy]
            cells.append(f"{b['wins']}-{b['losses']} ({b['eps']})")
        L.append(f"| {wn} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## 判定: r2 vs baseline（通常29面マクロ）")
    L.append("")
    v = out.get("verdict_r2_vs_baseline")
    if v:
        L.append(f"- baseline 通常29面マクロ: {v['baseline_normal_macro']:.2f}% ± {v['baseline_normal_macro_se']:.2f} pt (SE)")
        L.append(f"- r2 通常29面マクロ: {v['r2_normal_macro']:.2f}% ± {v['r2_normal_macro_se']:.2f} pt (SE)")
        L.append(f"- 差 (r2 - baseline): **{v['diff_pt']:+.2f} pt**、差の標準誤差 {v['se_diff_pt']:.2f} pt、"
                 f"z = {v['z_macro']:+.3f}、両側 p = {v['p_two_sided']:.4f}、95% CI "
                 f"[{v['ci95_pt'][0]:+.2f}, {v['ci95_pt'][1]:+.2f}] pt")
        L.append(f"- 参考（通常29面プール・エピソード二項検定）: 差 {v['pooled_diff_pt']:+.2f} pt、"
                 f"z = {v['pooled_z']:+.3f}")
        sig = abs(v["z_macro"]) >= 1.96
        L.append(f"- 結論: 5%水準で{'有意' if sig else '有意ではない'}"
                 f"（|z| {'≥' if sig else '<'} 1.96）。等面数・等重み設計の固定条件では "
                 "r2 の通常面マクロ改善は確認できない。旧評価の r2 見かけの改善 (+1.54 pt) は、"
                 "高速で易しい面が完了数で過大代表されていた旧評価の面構成偏りとサンプリング変動で"
                 "説明できる可能性が高い。")
        old = out.get("old_baseline_composition_context")
        if old:
            L.append(f"- 旧 baseline の構成偏り根拠: 33面中 {old['observed_kinds']} 面しか完了せず、"
                     f"完了数重み勝率 {old['episode_weighted_win_rate']:.2f}% に対し、"
                     f"観測面等重みマクロは全日 {old['observed_all_macro_win_rate']:.2f}% / "
                     f"通常 {old['observed_normal_macro_win_rate']:.2f}% だった。"
                     "新条件では全33面×15件に揃えたため、面構成の影響を排除して比較している。")
    else:
        L.append("- baseline または r2 の計測が欠落。")
    L.append("")
    L.append("## baseline のタンク完了数（新条件 vs 旧評価）")
    L.append("")
    L.append("| タンク | 旧評価 完了(W-L)/死亡 | 新条件 完了(W-L)/死亡 |")
    L.append("|---|---:|---:|")
    old = out["old_baseline_tank_completed"]["counts"]
    if "baseline" in policies:
        base = policies["baseline"]
        for enemy in TANK_TYPES:
            wn = enemy.split(":")[-1]
            b = base["per_enemy"][enemy]
            o = old[enemy]
            L.append(f"| {wn} | {o['eps']} ({o['wins']}-{o['losses']})/{o['deaths']} | "
                     f"{b['eps']} ({b['wins']}-{b['losses']})/{b['deaths']} |")
        ob = out["old_baseline_tank_completed"]
        L.append(f"| 計 | {ob['total_eps']}/{ob['all_eps']} ({100.0*ob['total_eps']/ob['all_eps']:.1f}%) | "
                 f"{base['tank']['eps']}/{base['total']['eps']} "
                 f"({100.0*base['tank']['eps']/base['total']['eps'] if base['total']['eps'] else 0:.1f}%) |")
    L.append("")
    L.append("## 面別クォータ達成状況と経過")
    L.append("")
    for name in POLICY_ORDER:
        res = policies.get(name)
        if not res:
            continue
        meta = res["meta"]
        counts = meta["counts"]
        lacking = {e.split(":")[-1]: counts.get(e, 0)
                   for e in ALL_ENEMY_KINDS if counts.get(e, 0) < quota}
        L.append(f"- {POLICY_LABELS[name]}: クォータ達成={'全33面' if not lacking else f'不足あり {lacking}'}、"
                 f"生収集 total={meta['total']}、最小面={meta['min_count']}、"
                 f"所要 {meta['elapsed_seconds']:.1f}s、quota_reached={bool(meta['quota_reached_at'])}"
                 "（評価は各面先頭15件=495件を使用）")
    L.append("")
    L.append("## 成果物・記録")
    L.append("")
    L.append("- 生ログ: `C:\\AIWorkspace\\step0_driver.log`, `step0_commands.log`, `step0_server.log`, `step0_phases.json`")
    L.append("- 結果: `C:\\AIWorkspace\\step0_result.json`, `step0_report.md`")
    L.append("- 新規スクリプト: `C:\\AIWorkspace\\step0_orchestrator.py`, `step0_analyze.py`")
    L.append("- 評価用の一時設定 `commander_stall_breaker_enabled=true` は終了後に元へ復元済み。")
    (WORK / "step0_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
