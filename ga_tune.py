# -*- coding: utf-8 -*-
"""
ga_tune : 遺伝的アルゴリズム（GA）で、アリコロニー（aco_grid）の3つのパラメータ
          evaporation, alpha, explore を自動で探す演習用ライブラリ

  （aco_grid.py と同じフォルダに置いて使う）

  evaluate()  : パラメータ1組を、チャレンジと同じやり方で試して成績 r を返す
  run()       : GA でパラメータを探す
  plot()      : 世代ごとの適応度とパラメータの移り変わりをグラフにする
  plot_tradeoff() : 試したすべての個体を「餌の数」と「生き残り」の図に描く（適応度関数の比べっこ用）
  check()     : 見つかったパラメータで aco_grid.challenge() を実行して確かめる

GA の流れ
  1. 個体 = パラメータ1組 (evaporation, alpha, explore)。最初の世代は範囲 ranges の中からでたらめに作る。
  2. 各個体でアリのシミュレーションを行い、成績 r から適応度関数 fitness で点数をつける。
  3. 点数の良い個体を親に選び（トーナメント選択）、
       交叉     : 確率 crossover_rate で、子の3つの値を、それぞれ親 a か親 b からもらう
       突然変異 : 3つの値それぞれ、確率 mutation_rate で少しずらす
                  （ずらす大きさ ≒ 範囲の幅 × mutation_size）
     で次の世代を作る。点数が一番良い elite 個はそのまま次の世代に残す。
  4. これを generations 世代くり返す。

適応度関数 fitness の書き方
  def my_fitness(r):
      return r["food"]
  r に入っている情報:
      r["food"]     運んだ餌の数（シード数回の平均）
      r["length"]   最後の 200 ステップに帰ったアリの道の長さ（平均、マス。帰ったアリがいなければ 999）
      r["alive"]    生き残ったアリの数（平均）
      r["eaten"]    捕食者に食べられたアリの数（平均。捕食者のいないステージでは 0）
      r["cleared"]  このステージのクリア条件を満たしたら True
      r["score"]    クリア条件の達成度（1 以上ならクリア。一番足りていない条件の割合）
      r["evaporation"], r["alpha"], r["explore"]  試したパラメータ
  値が大きいほど「良い個体」として親に選ばれやすくなる。
"""
import time
import numpy as np
import matplotlib.pyplot as plt

import aco_grid as aco
from aco_grid import InputError, CHALLENGES

PARAMS = ("evaporation", "alpha", "explore")
DEFAULT_RANGES = {"evaporation": (0.0, 0.3), "alpha": (0.0, 5.0), "explore": (0.0, 0.3)}
_LIMITS = {"evaporation": (0.0, 1.0), "alpha": (-10.0, 20.0), "explore": (0.0, 1.0)}
_JP = {"evaporation": "揮発率", "alpha": "フェロモンを信じる度合い", "explore": "でたらめに動く確率"}
DECIMALS = 3          # パラメータは小数第3位までに丸める
NO_TRIP_LENGTH = 999.0


class _FitnessError(Exception):
    pass


def _report(e):
    aco._report(e)


def _check_stage(stage):
    if stage not in CHALLENGES:
        raise InputError("ステージ（stage）は %s のどれかにしてください（入力: %r）"
                         % (", ".join(map(str, CHALLENGES)), stage))


def _check_seeds(seeds, stage):
    if seeds is None:
        return tuple(CHALLENGES[stage]["seeds"])
    try:
        seeds = tuple(seeds)
    except TypeError:
        seeds = (seeds,)
    if not seeds or not all(aco._is_num(s) and s == int(s) for s in seeds):
        raise InputError("シード（seeds）は (0, 1, 2) のような整数の並びにしてください（入力: %r）" % (seeds,))
    return tuple(int(s) for s in seeds)


def _check_ranges(ranges):
    out = dict(DEFAULT_RANGES)
    if ranges is None:
        return out
    if not isinstance(ranges, dict):
        raise InputError("範囲（ranges）は {\"alpha\": (0, 5)} のような辞書で書いてください（入力: %r）" % (ranges,))
    for k, v in ranges.items():
        if k not in PARAMS:
            raise InputError("範囲（ranges）に書けるのは %s だけです（入力: %r）" % (", ".join(PARAMS), k))
        try:
            lo, hi = v
        except (TypeError, ValueError):
            raise InputError("%s の範囲は (最小, 最大) の形で書いてください（入力: %r）" % (k, v))
        L0, L1 = _LIMITS[k]
        lo = aco._num(k, _JP[k] + "の範囲の最小", lo, L0, L1)
        hi = aco._num(k, _JP[k] + "の範囲の最大", hi, L0, L1)
        if lo > hi:
            raise InputError("%s の範囲は (最小, 最大) の順に書いてください（入力: %r）" % (k, v))
        out[k] = (lo, hi)
    return out


# ---------------------------------------------------------------------------
# 1組のパラメータを試す
# ---------------------------------------------------------------------------
def _evaluate(stage, p, seeds, world=None):
    c = CHALLENGES[stage]
    world = aco._stage_world(stage, {}) if world is None else world
    steps = world["steps"]
    foods, lens, alive, eaten = [], [], [], []
    for sd in seeds:
        r = aco.simulate(evaporation=p["evaporation"], alpha=p["alpha"], explore=p["explore"],
                         seed=sd, verbose=False, record_every=10 ** 7, **world)
        if r is None:
            raise InputError("シミュレーションを実行できませんでした（パラメータ: %r）" % (p,))
        L = [l for (t, l) in r["trips"] if t > steps - 200]
        foods.append(r["collected"][-1])
        lens.append(float(np.mean(L)) if L else NO_TRIP_LENGTH)
        alive.append(r["alive"])
        eaten.append(r.get("eaten_n", 0))
    food, length, alv = float(np.mean(foods)), float(np.mean(lens)), float(np.mean(alive))
    ratios = [food / c["need_food"]]
    if c["max_len"] is not None:
        ratios.append(c["max_len"] / length)
    if c["min_alive"] is not None:
        ratios.append(alv / c["min_alive"])
    score = float(min(ratios))
    res = {"food": round(food, 1), "length": round(length, 1), "alive": round(alv, 1),
           "eaten": round(float(np.mean(eaten)), 1),
           "cleared": score >= 1.0,
           "score": round(score, 3)}
    res.update(p)
    return res


def evaluate(stage, evaporation, alpha, explore, seeds=None, **predator_settings):
    """パラメータ1組をチャレンジと同じやり方（同じシード）で試して、成績 r を返す。
    例: ga.evaluate(1, 0.05, 2.0, 0.05)
        ga.evaluate(4, 0.05, 2.0, 0.05, predators=3)   # 捕食者の設定も変えられる"""
    try:
        _check_stage(stage)
        seeds = _check_seeds(seeds, stage)
        p = {"evaporation": aco._num("evaporation", _JP["evaporation"], evaporation, 0, 1),
             "alpha": aco._num("alpha", _JP["alpha"], alpha, -10, 20),
             "explore": aco._num("explore", _JP["explore"], explore, 0, 1)}
        world = aco._stage_world(stage, predator_settings)
        return _evaluate(stage, p, seeds, world)
    except InputError as e:
        _report(e)
        return None


def default_fitness(r):
    """標準の適応度：運んだ餌の数"""
    return r["food"]


def _call_fitness(fitness, r):
    name = getattr(fitness, "__name__", "fitness")
    try:
        v = fitness(dict(r))
    except Exception as e:
        raise _FitnessError("適応度関数 %s の中でエラーが起きました → %s: %s" % (name, type(e).__name__, e))
    if isinstance(v, (bool, np.bool_)):
        v = float(v)
    if not aco._is_num(v) or not np.isfinite(v):
        raise _FitnessError("適応度関数 %s は数を return してください（いま返ってきた値: %r）\n"
                            "   return を書き忘れていないか、すべての場合で数を返しているか確認してください。"
                            % (name, v))
    return float(v)


# ---------------------------------------------------------------------------
# GA
# ---------------------------------------------------------------------------
class GAResult(dict):
    """run() の結果。中身は辞書（res["best_params"] など）。
    evaporation, alpha, explore = result.params  で、見つかった3つの値を取り出せる。"""

    @property
    def params(self):
        """見つかった一番のパラメータ (evaporation, alpha, explore)"""
        bp = self["best_params"]
        return bp["evaporation"], bp["alpha"], bp["explore"]
    def __repr__(self):
        bp = self["best_params"]
        return ("<GA の結果: ステージ%d, %d 世代 × %d 個体, 一番: evaporation=%g, alpha=%g, explore=%g"
                "（適応度 %.3g）>" % (self["stage"], len(self["history"]), self["settings"]["pop_size"],
                                     bp["evaporation"], bp["alpha"], bp["explore"], self["best_fitness"]))


def _fmt(p):
    return "evaporation=%.3f, alpha=%.2f, explore=%.3f" % (p["evaporation"], p["alpha"], p["explore"])


def _r_text(stage, r):
    c = CHALLENGES[stage]
    s = "餌 %.0f 個" % r["food"]
    if c["max_len"] is not None:
        s += "、道 %s マス" % ("%.1f" % r["length"] if r["length"] < NO_TRIP_LENGTH else "—")
    if c["min_alive"] is not None:
        s += "、生き残り %.1f 匹" % r["alive"]
    return s


def run(stage, pop_size=16, generations=10, crossover_rate=0.8, mutation_rate=0.3,
        mutation_size=0.1, tournament=3, elite=1, fitness=None, ranges=None, seeds=None,
        seed=0, verbose=True, **predator_settings):
    """GA でステージ stage の evaporation, alpha, explore を探す。

    pop_size       : 1世代の個体の数（パラメータの組の数）
    generations    : 世代の数
    crossover_rate : 交叉率（親2つから値をもらう確率、0〜1）
    mutation_rate  : 突然変異率（3つの値それぞれが、少しずれる確率、0〜1）
    mutation_size  : 突然変異でずらす大きさ（範囲の幅の何倍くらいか）
    tournament     : トーナメント選択で、点数を比べる候補の数
    elite          : 点数が一番良いものから何個を、そのまま次の世代に残すか
    fitness        : 適応度関数（省略すると default_fitness ＝ 運んだ餌の数）
    ranges         : 探す範囲。例 {"alpha": (0, 5)}（書かなかったものは DEFAULT_RANGES）
    seeds          : シミュレーションに使う乱数の種（省略するとチャレンジと同じ）
    seed           : GA 自体の乱数の種
    steps, n_ants, lifespan, width, height, nest, foods, food_size, walls, add_walls, door,
    door_open_at, predators, predator_speed, predator_sight, predator_range, predator_hungry,
    predator_lifespan
                   : アリの数・マップの広さ・巣と餌の位置・捕食者の設定（aco.challenge() と同じ書き方。
                     例 steps=800, n_ants=50, predators=3）
    """
    try:
        _check_stage(stage)
        pop_size = aco._int("pop_size", "個体の数", pop_size, 2, 1000)
        generations = aco._int("generations", "世代の数", generations, 1, 1000)
        crossover_rate = aco._num("crossover_rate", "交叉率", crossover_rate, 0, 1)
        mutation_rate = aco._num("mutation_rate", "突然変異率", mutation_rate, 0, 1)
        mutation_size = aco._num("mutation_size", "突然変異の大きさ", mutation_size, 0, 10)
        tournament = aco._int("tournament", "トーナメントの大きさ", tournament, 1, pop_size)
        elite = aco._int("elite", "そのまま残す個体の数", elite, 0, pop_size - 1)
        ranges = _check_ranges(ranges)
        seeds = _check_seeds(seeds, stage)
        if fitness is None:
            fitness = default_fitness
        elif not callable(fitness):
            raise InputError("適応度関数（fitness）には関数の名前を入れてください"
                             "（例: fitness=my_fitness。後ろに () はつけない）（入力: %r）" % (fitness,))
        world = aco._stage_world(stage, predator_settings)
    except InputError as e:
        _report(e)
        return None

    rng = np.random.default_rng(seed)
    c = CHALLENGES[stage]
    fname = getattr(fitness, "__name__", "fitness")

    def rnd(p):
        return {k: round(float(np.clip(p[k], *ranges[k])), DECIMALS) for k in PARAMS}

    def random_ind():
        return rnd({k: rng.uniform(*ranges[k]) for k in PARAMS})

    cache = {}

    def score(p):
        key = tuple(p[k] for k in PARAMS)
        if key not in cache:
            r = _evaluate(stage, p, seeds, world)
            cache[key] = (r, _call_fitness(fitness, r))
        return cache[key]

    def select(scored):
        cand = rng.choice(len(scored), size=tournament, replace=False)
        return scored[max(cand, key=lambda j: scored[j][1])][0]

    if verbose:
        print("===== GA でステージ%d「%s」のパラメータを探す =====" % (stage, c["title"]))
        print("設定: pop_size=%d, generations=%d, crossover_rate=%g, mutation_rate=%g, "
              "mutation_size=%g, tournament=%d, elite=%d, fitness=%s"
              % (pop_size, generations, crossover_rate, mutation_rate, mutation_size,
                 tournament, elite, fname))
        print("探す範囲: " + ", ".join("%s %g〜%g" % (k, *ranges[k]) for k in PARAMS))
        if predator_settings:
            print(aco._settings_text(predator_settings))
        print("クリア条件: " + aco._goal_text(c, world))
        print("（1個体ごとに %d 回シミュレーションするので、少し時間がかかります）\n" % len(seeds))

    pop = [random_ind() for _ in range(pop_size)]
    history = []
    best = None
    t0 = time.time()
    try:
        for gen in range(generations):
            tg = time.time()
            scored = [(p, score(p)[1], score(p)[0]) for p in pop]
            scored.sort(key=lambda x: -x[1])
            history.append(scored)
            if best is None or scored[0][1] > best[1]:
                best = scored[0]
            if verbose:
                p, f, r = scored[0]
                print("第%2d世代: 一番 適応度 %-8.4g（%s → %s）%s  平均 %.4g  [%.0f 秒]"
                      % (gen + 1, f, _fmt(p), _r_text(stage, r), " ★クリア" if r["cleared"] else "",
                         np.mean([s[1] for s in scored]), time.time() - tg))
            if gen == generations - 1:
                break
            new = [dict(s[0]) for s in scored[:elite]]
            while len(new) < pop_size:
                a = select(scored)
                if rng.random() < crossover_rate:
                    b = select(scored)
                    child = {k: (a[k] if rng.random() < 0.5 else b[k]) for k in PARAMS}
                else:
                    child = dict(a)
                for k in PARAMS:
                    if rng.random() < mutation_rate:
                        w = ranges[k][1] - ranges[k][0]
                        child[k] = child[k] + rng.normal(0, mutation_size * w)
                new.append(rnd(child))
            pop = new
    except _FitnessError as e:
        print("⚠ " + str(e))
        print("   関数を直して、そのセルと、このセルをもう一度実行してください。")
        return None
    except InputError as e:
        _report(e)
        return None

    res = GAResult(stage=stage, history=history, best_params=dict(best[0]), best_fitness=best[1],
                   best_r=best[2], n_evaluations=len(cache), seconds=time.time() - t0,
                   settings=dict(pop_size=pop_size, generations=generations,
                                 crossover_rate=crossover_rate, mutation_rate=mutation_rate,
                                 mutation_size=mutation_size, tournament=tournament, elite=elite,
                                 fitness=fname, ranges=ranges, seeds=seeds, seed=seed,
                                 predator_settings=dict(predator_settings)))
    if verbose:
        bp = best[0]
        print("\n見つかった一番のパラメータ: %s" % _fmt(bp))
        print("  成績: %s%s" % (_r_text(stage, best[2]), "  ★クリア条件を満たしています" if best[2]["cleared"] else ""))
        print("  （試したパラメータの組: %d 通り、かかった時間: %.0f 秒）" % (len(cache), time.time() - t0))
        extra = ", **settings" if predator_settings else ""
        print("  evaporation, alpha, explore = result.params  で取り出して、")
        print("  aco.show(%d, evaporation, alpha, explore%s) で動きを見よう"
              "（クリア判定は aco.challenge(%d, evaporation, alpha, explore%s)）"
              % (stage, extra, stage, extra))
    return res


# ---------------------------------------------------------------------------
# 表示
# ---------------------------------------------------------------------------
def plot(res):
    """世代ごとの適応度と、3つのパラメータの移り変わりをグラフにする。
    点 = 1つ1つの個体（色が濃いほど適応度が高い、★ = クリア条件を満たした）、
    赤い線 = その世代で一番の個体"""
    if res is None:
        print("表示できる結果がありません（上のセルでエラーが出ていないか確認してください）")
        return
    H = res["history"]
    G = np.arange(1, len(H) + 1)
    allf = np.array([s[1] for gen in H for s in gen])
    lo, hi = allf.min(), allf.max()
    norm = plt.Normalize(lo, hi if hi > lo else lo + 1)
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    ax = axes[0]
    ax.plot(G, [gen[0][1] for gen in H], "-o", color="#e03131", ms=4, label="best")
    ax.plot(G, [np.mean([s[1] for s in gen]) for gen in H], "-o", color="#1c7ed6", ms=4, label="average")
    ax.set_title("fitness (%s)" % res["settings"]["fitness"], fontsize=10)
    ax.legend(fontsize=8)
    rng = np.random.default_rng(0)
    for ax, k in zip(axes[1:], PARAMS):
        for g, gen in zip(G, H):
            x = g + rng.uniform(-0.18, 0.18, len(gen))
            y = [s[0][k] for s in gen]
            f = [s[1] for s in gen]
            cl = np.array([s[2]["cleared"] for s in gen])
            ax.scatter(x[~cl], np.array(y)[~cl], c=np.array(f)[~cl], cmap=cmap, norm=norm,
                       s=22, edgecolors="none", zorder=2)
            ax.scatter(x[cl], np.array(y)[cl], c=np.array(f)[cl], cmap=cmap, norm=norm,
                       s=70, marker="*", edgecolors="#212529", linewidths=0.4, zorder=3)
        ax.plot(G, [gen[0][0][k] for gen in H], "-", color="#e03131", lw=1.5, zorder=4)
        ax.set_ylim(*res["settings"]["ranges"][k])
        ax.set_title(k, fontsize=10)
    for ax in axes:
        ax.set_xlabel("generation")
        ax.grid(alpha=0.3)
        ax.set_xticks(G if len(G) <= 12 else G[::max(1, len(G) // 10)])
    fig.tight_layout()
    plt.show()


_COLORS = ["#1c7ed6", "#e8590c", "#2f9e44", "#ae3ec9", "#f08c00", "#0c8599", "#e03131", "#495057"]


def plot_tradeoff(*results, labels=None):
    """GA が試したすべての個体を「運んだ餌の数」と「生き残り（または道の長さ）」の図に描く。
    薄い緑の範囲 = クリア条件を満たす範囲、★ = その GA で一番だった個体。
    結果を複数渡すと、適応度関数ごとの違いを比べられる。
      例: ga.plot_tradeoff(result1, result2, result3)"""
    results = [r for r in results if r is not None]
    if not results:
        print("表示できる結果がありません（上のセルでエラーが出ていないか確認してください）")
        return
    stage = results[0]["stage"]
    if any(r["stage"] != stage for r in results):
        print("⚠ 同じステージの結果どうしを渡してください")
        return
    c = CHALLENGES[stage]
    if labels is None:
        labels = [r["settings"]["fitness"] for r in results]
    use_alive = c["min_alive"] is not None
    ykey = "alive" if use_alive else "length"
    ylabel = "ants alive (average)" if use_alive else "path length (average)"
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    xs_all, ys_all = [], []
    for j, (res, lab) in enumerate(zip(results, labels)):
        col = _COLORS[j % len(_COLORS)]
        pts = {}
        for gen in res["history"]:
            for p, f, r in gen:
                y = r[ykey]
                if not use_alive and y >= NO_TRIP_LENGTH:
                    continue
                pts[tuple(p[k] for k in PARAMS)] = (r["food"], y)
        if pts:
            x, y = np.array(list(pts.values())).T
            ax.scatter(x, y, s=14, color=col, alpha=0.35, edgecolors="none")
            xs_all += list(x)
            ys_all += list(y)
        b = res["best_r"]
        by = b[ykey]
        if use_alive or by < NO_TRIP_LENGTH:
            ax.scatter([b["food"]], [by], s=260, marker="*", color=col, edgecolors="#212529",
                       linewidths=0.8, zorder=5, label="%s (best: food %.0f, %s %.1f)"
                       % (lab, b["food"], "alive" if use_alive else "length", by))
    xmax = max(xs_all + [c["need_food"]]) * 1.08 + 1
    ax.set_xlim(0, xmax)
    if use_alive:
        ymax = max(ys_all + [c["min_alive"]]) * 1.1 + 0.5
        ax.set_ylim(0, ymax)
        ax.axvspan(c["need_food"], xmax, ymin=c["min_alive"] / ymax, ymax=1, color="#b2f2bb",
                   alpha=0.5, zorder=0, label="clear zone")
        ax.axhline(c["min_alive"], color="#2f9e44", lw=1, ls="--")
    else:
        ymax = max(ys_all + [c["max_len"] or 0]) * 1.1 + 1
        ax.set_ylim(0, ymax)
        if c["max_len"] is not None:
            ax.axvspan(c["need_food"], xmax, ymin=0, ymax=c["max_len"] / ymax, color="#b2f2bb",
                       alpha=0.5, zorder=0, label="clear zone")
            ax.axhline(c["max_len"], color="#2f9e44", lw=1, ls="--")
        else:
            ax.axvspan(c["need_food"], xmax, color="#b2f2bb", alpha=0.5, zorder=0, label="clear zone")
    ax.axvline(c["need_food"], color="#2f9e44", lw=1, ls="--")
    ax.set_xlabel("food collected (average)")
    ax.set_ylabel(ylabel)
    ax.set_title("stage %d: every parameter set the GA tried" % stage, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    plt.show()


def check(res, animation=True, speed=1.0, every=None):
    """見つかった一番のパラメータで aco_grid.challenge() を実行して確かめる。"""
    if res is None:
        print("確かめる結果がありません（上のセルでエラーが出ていないか確認してください）")
        return None
    bp = res["best_params"]
    kw = dict(animation=animation, speed=speed)
    import inspect
    if "every" in inspect.signature(aco.challenge).parameters:
        kw["every"] = every
    kw.update(res["settings"].get("predator_settings", {}))
    return aco.challenge(res["stage"], bp["evaporation"], bp["alpha"], bp["explore"], **kw)
