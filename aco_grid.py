# -*- coding: utf-8 -*-
"""
aco_grid : アリの餌集め（グリッド版アントコロニー）演習用ライブラリ

  simulate()  : アリの餌集めをシミュレーションする
  show()      : 各アリの位置とフェロモンの濃さをアニメーション表示
  show_map()  : 巣・餌・壁の配置だけを確認する
  wall()      : 長方形の壁を作る
  choice_probabilities() : 次のマスを選ぶ確率を計算する（手計算の答え合わせ用）
  challenge_map() / challenge() : パラメータ調整チャレンジ（ステージ1〜3）

座標は (x, y)。左下が (0, 0)、x は右向き、y は上向き。

アリのルール
  1. 餌を探しているアリ（黒い点）は、上下左右のマスから1つを選んで進む。
     フェロモンが濃いマスほど選ばれやすい（確率 ∝ (フェロモン + 0.01)^alpha）。
     ただし確率 explore で、フェロモンを無視してでたらめに進む。
     来た方向へすぐ引き返すことはしない（行き止まりを除く）。
  2. 餌を見つけたアリ（赤い点）は、今回の旅で通ったことのあるマスだけを使って、
     一番短い帰り道で巣へ帰る（ぐるぐる回った部分は自然に省かれる）。
     帰りながら、通るマスにフェロモンを置く。置く量は 10 ÷ 道の長さ
     （短い道を見つけたアリほど濃く置く）。
  3. 毎ステップ、すべてのマスのフェロモンが揮発率 evaporation の割合だけ消える。
  （寿命 lifespan を指定した場合）巣を出てから lifespan ステップ以内に餌を見つけられない
  アリは死んでしまう（灰色の × で表示）。餌を見つけると寿命はリセットされる。
  （捕食者 predators を置いた場合）捕食者（紫の◆）は1ステップに predator_speed マス動く。
  アリを食べると predator_rest ステップのあいだ満腹（薄紫の◆）になり、アリを食べずにゆっくり歩く。
  なわばり（すみかから predator_range マス以内）の中を歩き回り、predator_sight マス以内に
  アリを見つけると追いかけて食べる（食べられたアリは赤い × で表示）。巣の中のアリは食べられない。
  predator_hungry ステップ食べられないと腹ぺこ（ピンクの◆）になり、なわばりを出てマップ中を探し回る。
  predator_starve ステップ食べられないと餓死する。
"""
from collections import deque
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import to_rgb

matplotlib.rcParams["animation.embed_limit"] = 60  # MB

try:
    from IPython.display import HTML
except ImportError:
    HTML = None

MOVES = [(0, 1), (1, 0), (0, -1), (-1, 0)]   # 上, 右, 下, 左
TAU0 = 0.01        # フェロモンが無いマスの基本の重み
DEPOSIT = 10.0     # 1匹が道全体に置くフェロモンの総量の目安
STRAIGHT = 2.0     # まっすぐ進むことの選ばれやすさ（何倍か）

class InputError(ValueError):
    pass


def _is_num(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _num(name, jp, v, lo, hi):
    if not _is_num(v):
        raise InputError("%s（%s）には数を入れてください（入力: %r）" % (jp, name, v))
    if not (lo <= v <= hi):
        raise InputError("%s（%s）は %g〜%g の範囲にしてください（入力: %g）" % (jp, name, lo, hi, v))
    return float(v)


def _int(name, jp, v, lo, hi):
    if not _is_num(v):
        raise InputError("%s（%s）には整数を入れてください（入力: %r）" % (jp, name, v))
    if v != int(v):
        raise InputError("%s（%s）は整数にしてください（入力: %g）" % (jp, name, v))
    v = int(v)
    if not (lo <= v <= hi):
        raise InputError("%s（%s）は %d〜%d の範囲にしてください（入力: %d）" % (jp, name, lo, hi, v))
    return v


def _point_list(name, jp, v, allow_amount=False):
    """[(x, y), ...] の形に直す。(x, y) 1つだけでも受け付ける。"""
    if v is None:
        return []
    try:
        v = list(v)
    except TypeError:
        raise InputError("%s（%s）は [(x, y), (x, y), ...] の形で書いてください（入力: %r）"
                         % (jp, name, v))
    if v and all(_is_num(e) for e in v):        # (16, 10) のように [ ] を忘れた場合
        v = [tuple(v)]
    out = []
    n_ok = (2, 3) if allow_amount else (2,)
    for p in v:
        try:
            p = tuple(p)
        except TypeError:
            raise InputError("%s（%s）は [(x, y), (x, y), ...] の形で書いてください（入力: %r）"
                             % (jp, name, v))
        if len(p) not in n_ok or not all(_is_num(e) for e in p):
            fmt = "(x, y) または (x, y, 量)" if allow_amount else "(x, y)"
            raise InputError("%s（%s）の各要素は %s の形にしてください（入力: %r）"
                             % (jp, name, fmt, p))
        out.append(p)
    return out


def _report(e):
    print("⚠ 入力エラー: " + str(e))
    print("   値を直して、もう一度このセルを実行してください。")


def wall(x0, y0, x1, y1):
    """(x0, y0) から (x1, y1) までの長方形の壁を作る（両端を含む）。"""
    xs = range(min(x0, x1), max(x0, x1) + 1)
    ys = range(min(y0, y1), max(y0, y1) + 1)
    return [(x, y) for x in xs for y in ys]


def choice_probabilities(pheromone, alpha=1.0, explore=0.0):
    """候補のマスのフェロモン量から、それぞれを選ぶ確率を計算して表示する。
    （手計算の答え合わせ用。まっすぐ進むボーナスは考えない）"""
    tau = np.asarray(pheromone, dtype=float)
    w = (tau + TAU0) ** alpha
    p = (1 - explore) * w / w.sum() + explore / len(w)
    print(" マス | フェロモン |   重み   | 選ばれる確率")
    for i in range(len(p)):
        print("  %2d  | %10.3g | %8.4f | %6.1f %%" % (i + 1, tau[i], w[i], 100 * p[i]))
    return p


def _shortest_home(start, goal, visited):
    """visited のマスだけを通って start から goal へ行く最短経路（BFS）。
    goal から start の手前までを、帰る順の逆（pop すると次のマス）で返す。"""
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        if c == goal:
            break
        for dx, dy in MOVES:
            n = (c[0] + dx, c[1] + dy)
            if n in visited and n not in prev:
                prev[n] = c
                q.append(n)
    path = []
    c = goal
    while c != start:
        path.append(c)
        c = prev[c]
    return path   # [goal(=巣), ..., start の隣]  → pop() で start の隣から順に出てくる


def _parse_foods(foods, food_size):
    out = []
    for f in foods:
        x, y = int(f[0]), int(f[1])
        amount = max(0, int(f[2])) if len(f) >= 3 else None   # None = 無限
        out.append([x, y, amount])
    return out


def simulate(nest=(3, 10), foods=((16, 10),), width=20, height=20, walls=(),
             n_ants=30, steps=400, evaporation=0.02, alpha=1.0, explore=0.05,
             door=(), door_open_at=None, lifespan=None, food_size=1, seed=0,
             record_every=2, verbose=True,
             predators=(), predator_speed=2, predator_sight=4, predator_range=None,
             predator_rest=0, predator_hungry=None, predator_starve=None):
    """アリの餌集めをシミュレーションする。

    nest        : 巣の座標 (x, y)
    foods       : 餌場の座標のリスト [(x, y), ...]
                  (x, y, 量) と書くと、その量だけ運ばれたら餌がなくなる
    width, height : マップの大きさ
    walls       : 壁のマスの座標のリスト（aco.wall() で作れる）
    n_ants      : アリの数
    steps       : シミュレーションするステップ数
    evaporation : フェロモンの揮発率（毎ステップこの割合が消える、0〜1）
    alpha       : フェロモンをどれだけ信じるか（大きいほど濃い道に従う）
    explore     : でたらめに動く確率（0〜1）
    door        : 扉のマスの座標のリスト。最初は壁として働く
    door_open_at: 扉が開く（壁が消える）ステップ
    lifespan    : 寿命。巣を出てからこのステップ数以内に餌を見つけないと死ぬ（None なら寿命なし）
    food_size   : 餌場の半径（1 なら 3×3 マス）
    predators   : 捕食者のすみかの座標のリスト [(x, y), ...]（省略すると捕食者なし）
                  数（例 3）だけ書くと、巣から離れた場所に自動で置く（毎回同じ配置）
    predator_speed : 捕食者が1ステップに動けるマス数
    predator_sight : 捕食者がアリに気づく距離（今いる場所からのマス数、壁をよけて測る）
    predator_range : 捕食者のなわばりの広さ（すみかからのマス数）。捕食者はなわばりの中を
                     うろうろ歩き回り、気づいたアリを追いかける。None ならマップ全体
    predator_rest  : アリを食べたあと満腹になっているステップ数。満腹のあいだはアリを食べず、
                     1ステップに1マスずつ、すみかへ帰ってなわばりの中を見回る
    predator_hungry: 最後に食べてからこのステップ数がたつと「腹ぺこ」になり、なわばりを出て
                     マップ全体を歩き回ってアリを探す（None なら腹ぺこにならない）
    predator_starve: 最後に食べてからこのステップ数がたつと餓死する（None なら餓死しない）
    """
    try:
        width = _int("width", "マップの幅", width, 2, 100)
        height = _int("height", "マップの高さ", height, 2, 100)
        n_ants = _int("n_ants", "アリの数", n_ants, 1, 1000)
        steps = _int("steps", "ステップ数", steps, 0, 20000)
        evaporation = _num("evaporation", "揮発率", evaporation, 0, 1)
        alpha = _num("alpha", "フェロモンを信じる度合い", alpha, -10, 20)
        explore = _num("explore", "でたらめに動く確率", explore, 0, 1)
        food_size = _int("food_size", "餌場の半径", food_size, 0, 5)
        record_every = _int("record_every", "記録の間隔", record_every, 1, 10 ** 7)
        nest_l = _point_list("nest", "巣の座標", nest)
        if len(nest_l) != 1:
            raise InputError("巣の座標（nest）は (x, y) を1つだけ書いてください（入力: %r）" % (nest,))
        nest = nest_l[0]
        if not (0 <= int(nest[0]) < width and 0 <= int(nest[1]) < height):
            raise InputError("巣の座標 %r がマップ（%d × %d、x は 0〜%d、y は 0〜%d）の外です"
                             % (nest, width, height, width - 1, height - 1))
        foods = _point_list("foods", "餌場の座標", foods, allow_amount=True)
        walls = _point_list("walls", "壁", walls)
        door = _point_list("door", "扉", door)
        if lifespan is not None:
            lifespan = _int("lifespan", "寿命", lifespan, 1, 10 ** 7)
        if door_open_at is not None:
            door_open_at = _int("door_open_at", "扉が開くステップ", door_open_at,
                                -10 ** 7, 10 ** 7)
        if _is_num(predators):                    # 数だけ指定 → 後で場所を決める
            predators = _int("predators", "捕食者の数", predators, 0, 100)
        else:
            predators = _point_list("predators", "捕食者のすみか", predators)
        predator_speed = _int("predator_speed", "捕食者の速さ", predator_speed, 0, 100)
        predator_sight = _int("predator_sight", "捕食者が気づく距離", predator_sight, 0, 10 ** 4)
        if predator_range is not None:
            predator_range = _int("predator_range", "捕食者のなわばりの広さ", predator_range, 0, 10 ** 4)
        predator_rest = _int("predator_rest", "捕食者が休むステップ数", predator_rest, 0, 10 ** 7)
        if predator_hungry is not None:
            predator_hungry = _int("predator_hungry", "捕食者が腹ぺこになるまでのステップ数",
                                   predator_hungry, 0, 10 ** 7)
        if predator_starve is not None:
            predator_starve = _int("predator_starve", "捕食者が餓死するまでのステップ数",
                                   predator_starve, 1, 10 ** 7)
    except InputError as e:
        _report(e)
        return None
    rng = np.random.default_rng(seed)
    W, H = width, height
    blocked = np.zeros((H, W), bool)
    for (x, y) in walls:
        x, y = int(x), int(y)
        if 0 <= x < W and 0 <= y < H:
            blocked[y, x] = True
    door_mask = np.zeros((H, W), bool)
    for (x, y) in door:
        x, y = int(x), int(y)
        if 0 <= x < W and 0 <= y < H:
            door_mask[y, x] = True
    blocked |= door_mask
    nest = (int(nest[0]), int(nest[1]))
    if blocked[nest[1], nest[0]]:
        _report(InputError("巣 %r が壁（または扉）の中にあります" % (nest,)))
        return None
    if door_open_at is not None and door_open_at <= 0:
        blocked &= ~door_mask          # 最初から開いている
    foods = _parse_foods(foods, food_size)
    food_id = -np.ones((H, W), int)          # そのマスがどの餌場か
    for k, (fx, fy, _) in enumerate(foods):
        for dx in range(-food_size, food_size + 1):
            for dy in range(-food_size, food_size + 1):
                x, y = fx + dx, fy + dy
                if 0 <= x < W and 0 <= y < H and not blocked[y, x]:
                    food_id[y, x] = k
    tau = np.zeros((H, W))

    # アリの状態
    pos = [nest] * n_ants
    heading = [int(rng.integers(4)) for _ in range(n_ants)]
    carrying = [False] * n_ants
    memory = [{nest} for _ in range(n_ants)]     # 今回の旅で通ったマス
    ret_path = [None] * n_ants
    ret_amount = [0.0] * n_ants
    ret_path_food = [0] * n_ants
    ret_len = [0] * n_ants
    active = [False] * n_ants
    dead = [False] * n_ants
    age = [0] * n_ants                           # 巣を出てから餌を見つけるまでの歩数
    jitter = 0 * rng.uniform(-0.22, 0.22, size=(n_ants, 2))
    collected = 0
    collected_by_food = [0] * len(foods)
    # 捕食者
    pred_home = []
    if isinstance(predators, int):
        predators = _place_predators(predators, nest, blocked, food_id)
    for (x, y) in predators:
        x, y = int(x), int(y)
        if not (0 <= x < W and 0 <= y < H) or blocked[y, x] or (x, y) == nest:
            _report(InputError("捕食者のすみか %r は、マップの中の、壁でも巣でもないマスにしてください"
                               % ((x, y),)))
            return None
        pred_home.append((x, y))
    pred_pos = list(pred_home)
    territory = []                       # 捕食者ごとのなわばり（マスの集合）
    for h in pred_home:
        dist = {h: 0}
        q = deque([h])
        while q:
            c = q.popleft()
            if predator_range is not None and dist[c] >= predator_range:
                continue
            for dx, dy in MOVES:
                n = (c[0] + dx, c[1] + dy)
                if (0 <= n[0] < W and 0 <= n[1] < H and not blocked[n[1], n[0]]
                        and n != nest and n not in dist):
                    dist[n] = dist[c] + 1
                    q.append(n)
        territory.append(set(dist))
    pred_heading = [0] * len(pred_home)
    pred_rng = np.random.default_rng([seed, 7])   # 捕食者用の乱数（アリの動きの乱数とは別）
    pred_rest = [0] * len(pred_home)
    pred_hunger = [0] * len(pred_home)            # 最後に食べてからのステップ数
    pred_alive = [True] * len(pred_home)
    everywhere = {(x, y) for y in range(H) for x in range(W)
                  if not blocked[y, x] and (x, y) != nest}
    eaten = [False] * n_ants

    hist = {"step": [], "tau": [], "ants": [], "carry": [], "active": [],
            "collected": [], "food_left": [], "door_closed": [], "dead": [],
            "predators": [], "eaten": [], "pred_hungry": [], "pred_full": []}
    trips = []   # (帰ってきたステップ, 道の長さ)

    def record(t):
        hist["step"].append(t)
        hist["tau"].append(tau.astype(np.float32).copy())
        hist["ants"].append(np.array(pos, float) + jitter)
        hist["carry"].append(np.array(carrying))
        hist["active"].append(np.array(active))
        hist["dead"].append(np.array(dead))
        hist["collected"].append(collected)
        hist["food_left"].append([f[2] for f in foods])
        hist["door_closed"].append(bool(door_mask.any() and blocked[door_mask].all()))
        P = np.array(pred_pos, float).reshape(-1, 2)
        P[~np.array(pred_alive, bool)] = np.nan          # 餓死した捕食者は表示しない
        hist["predators"].append(P)
        hist["pred_hungry"].append(np.array([is_hungry(k) for k in range(len(pred_pos))], bool))
        hist["pred_full"].append(np.array([r > 0 for r in pred_rest], bool))
        hist["eaten"].append(np.array(eaten))

    def is_hungry(k):
        return predator_hungry is not None and pred_hunger[k] >= predator_hungry

    def bite(k):
        """捕食者 k と同じマスにいるアリを食べる。食べたら True。"""
        ate = False
        for i in range(n_ants):
            if active[i] and pos[i] == pred_pos[k] and pos[i] != nest:
                active[i] = False
                dead[i] = True
                eaten[i] = True
                ate = True
        if ate:
            pred_rest[k] = predator_rest
            pred_hunger[k] = 0
        return ate

    def predator_step(k, calm=False):
        """捕食者 k を1マス動かす：近くのアリを追いかける。いなければ、なわばりの中を歩き回る。
        腹ぺこのときは、なわばりを出てマップ全体を歩き回ってアリを探す。"""
        start = pred_pos[k]
        hungry = is_hungry(k) and not calm
        area = everywhere if hungry else territory[k]
        if not hungry and start not in area:        # なわばりの外にいる → すみかへ戻る
            prev = {start: None}
            q = deque([start])
            while q:
                c = q.popleft()
                if c == pred_home[k]:
                    break
                for dx, dy in MOVES:
                    n = (c[0] + dx, c[1] + dy)
                    if n in everywhere and n not in prev:
                        prev[n] = c
                        q.append(n)
            if pred_home[k] not in prev:
                return
            c = pred_home[k]
            while prev[c] != start:
                c = prev[c]
            pred_heading[k] = MOVES.index((c[0] - start[0], c[1] - start[1]))
            pred_pos[k] = c
            return
        targets = {pos[i] for i in range(n_ants) if active[i] and pos[i] in area}
        prev = {start: None}
        dist = {start: 0}
        q = deque([start])
        goal = None
        while targets and q and not calm:
            c = q.popleft()
            if c in targets:
                goal = c
                break
            if dist[c] >= predator_sight:
                continue
            for dx, dy in MOVES:
                n = (c[0] + dx, c[1] + dy)
                if n in area and n not in prev:
                    prev[n] = c
                    dist[n] = dist[c] + 1
                    q.append(n)
        if goal is not None and goal != start:     # 見つけたアリを追いかける
            c = goal
            while prev[c] != start:
                c = prev[c]
            pred_heading[k] = MOVES.index((c[0] - start[0], c[1] - start[1]))
            pred_pos[k] = c
            return
        # 歩き回る（なるべくまっすぐ、ときどき曲がる）
        opts = [d for d, (dx, dy) in enumerate(MOVES) if (start[0] + dx, start[1] + dy) in area]
        if not opts:
            return
        back = (pred_heading[k] + 2) % 4
        if len(opts) > 1 and back in opts:
            opts.remove(back)
        if pred_heading[k] in opts and pred_rng.random() < 0.7:
            d = pred_heading[k]
        else:
            d = opts[int(pred_rng.integers(len(opts)))]
        pred_heading[k] = d
        pred_pos[k] = (start[0] + MOVES[d][0], start[1] + MOVES[d][1])

    record(0)
    for t in range(1, steps + 1):
        # 1ステップに1匹ずつ巣から出発する
        if t <= n_ants:
            active[t - 1] = True
        if door_open_at is not None and t == door_open_at:
            blocked &= ~door_mask
        tau *= (1.0 - evaporation)
        for i in range(n_ants):
            if not active[i]:
                continue
            if carrying[i]:
                # 来た道を逆にたどって帰る
                nxt = ret_path[i].pop()
                tau[nxt[1], nxt[0]] += ret_amount[i]
                heading[i] = MOVES.index((nxt[0] - pos[i][0], nxt[1] - pos[i][1])) \
                    if nxt != pos[i] else heading[i]
                pos[i] = nxt
                if nxt == nest:
                    carrying[i] = False
                    collected += 1
                    collected_by_food[ret_path_food[i]] += 1
                    trips.append((t, ret_len[i]))
                    memory[i] = {nest}
                    age[i] = 0
                    heading[i] = (heading[i] + 2) % 4   # 向きを変えて再出発
                continue
            # 餌を探す
            age[i] += 1
            if lifespan is not None and age[i] > lifespan:
                active[i] = False                # 寿命が尽きた
                dead[i] = True
                continue
            x, y = pos[i]
            opts = []
            for d, (dx, dy) in enumerate(MOVES):
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H and not blocked[ny, nx]:
                    opts.append(d)
            back = (heading[i] + 2) % 4
            if not opts:                 # 四方を壁に囲まれていて動けない
                continue
            if len(opts) > 1 and back in opts:
                opts.remove(back)
            if rng.random() < explore:
                d = opts[int(rng.integers(len(opts)))]
            else:
                w = np.array([(tau[y + MOVES[d][1], x + MOVES[d][0]] + TAU0) ** alpha
                              * (STRAIGHT if d == heading[i] else 1.0) for d in opts])
                d = opts[int(rng.choice(len(opts), p=w / w.sum()))]
            heading[i] = d
            npos = (x + MOVES[d][0], y + MOVES[d][1])
            pos[i] = npos
            memory[i].add(npos)
            k = food_id[npos[1], npos[0]]
            if k >= 0 and (foods[k][2] is None or foods[k][2] > 0):
                if foods[k][2] is not None:
                    foods[k][2] -= 1
                carrying[i] = True
                age[i] = 0
                ret_path[i] = _shortest_home(npos, nest, memory[i])
                L = max(1, len(ret_path[i]))
                ret_amount[i] = DEPOSIT / L
                ret_path_food[i] = k
                ret_len[i] = L
                tau[npos[1], npos[0]] += ret_amount[i]
                if not ret_path[i]:              # 巣のすぐ隣に餌
                    ret_path[i] = [nest]
        # 捕食者が動いて、アリを食べる
        for k in range(len(pred_pos)):
            if not pred_alive[k]:
                continue
            pred_hunger[k] += 1
            if predator_starve is not None and pred_hunger[k] > predator_starve:
                pred_alive[k] = False                   # 餓死
                continue
            if pred_rest[k] > 0:                       # 満腹：食べずにゆっくり歩く
                pred_rest[k] -= 1
                pred_hunger[k] = 0
                predator_step(k, calm=True)
                continue
            if bite(k):
                continue
            for _ in range(predator_speed):
                predator_step(k)
                if bite(k):
                    break
        if t % record_every == 0 or t == steps:
            record(t)

    res = {k: v for k, v in hist.items()}
    res.update(width=W, height=H, nest=nest, foods=foods, food_cells=food_id >= 0,
               food_id=food_id, blocked=blocked, door=door_mask, trips=trips,
               collected_by_food=collected_by_food, lifespan=lifespan,
               alive=n_ants - sum(dead), n_ants=n_ants, eaten_n=sum(eaten),
               predator_home=pred_home, predators_alive=sum(pred_alive),
               params=dict(n_ants=n_ants, steps=steps, evaporation=evaporation,
                           alpha=alpha, explore=explore))
    if verbose:
        print("%d ステップで運んだ餌の数: %d 個" % (steps, collected))
        if len(foods) > 1:
            for k, f in enumerate(foods):
                print("   餌場%d (%d, %d) から: %d 個" % (k + 1, f[0], f[1], collected_by_food[k]))
        if lifespan is not None or pred_home:
            print("生き残ったアリ: %d 匹 / %d 匹" % (n_ants - sum(dead), n_ants))
        if pred_home:
            print("捕食者に食べられたアリ: %d 匹" % sum(eaten))
            if predator_starve is not None:
                print("餓死した捕食者: %d 匹 / %d 匹" % (len(pred_home) - sum(pred_alive), len(pred_home)))
        recent = [L for (tt, L) in trips if tt > steps - 100]
        if recent:
            print("最後の 100 ステップに巣へ帰ったアリが通った道の長さ: 平均 %.1f マス（%d 匹）"
                  % (np.mean(recent), len(recent)))
        else:
            print("最後の 100 ステップに巣へ帰ったアリはいません")
    return res


def _place_predators(n, nest, blocked, food_id):
    """捕食者 n 匹のすみかを、巣から 6 マス以上、なるべくお互いに離れた場所に決める（毎回同じ）。"""
    H, W = blocked.shape
    dist = {nest: 0}
    q = deque([nest])
    while q:
        c = q.popleft()
        for dx, dy in MOVES:
            m = (c[0] + dx, c[1] + dy)
            if 0 <= m[0] < W and 0 <= m[1] < H and not blocked[m[1], m[0]] and m not in dist:
                dist[m] = dist[c] + 1
                q.append(m)
    cand = [c for c, d in dist.items() if d >= 6 and food_id[c[1], c[0]] < 0]
    if not cand:
        cand = [c for c in dist if c != nest]
    rng = np.random.default_rng(12345)
    out = []
    for _ in range(n):
        far = [c for c in cand if all(abs(c[0] - o[0]) + abs(c[1] - o[1]) >= 4 for o in out)]
        pool = far if far else cand
        out.append(pool[int(rng.integers(len(pool)))])
    return out


def show_map(nest=(3, 10), foods=((16, 10),), width=20, height=20, walls=(),
             door=(), food_size=1, predators=()):
    """巣・餌・壁・扉（こげ茶）の配置だけを表示する。"""
    res = simulate(nest=nest, foods=foods, width=width, height=height, walls=walls,
                   door=door, n_ants=1, steps=1, food_size=food_size, verbose=False,
                   predators=predators)
    if res is None:
        return
    fig, ax = plt.subplots(figsize=_figsize(res))
    _draw_base(ax, res)
    if res["door"].any():
        W, H = res["width"], res["height"]
        dimg = np.zeros((H, W, 4))
        dimg[res["door"]] = list(to_rgb("#a9713a")) + [1.0]
        ax.imshow(dimg, origin="lower", extent=(-.5, W - .5, -.5, H - .5), zorder=3,
                  interpolation="nearest")
    for (px, py) in res["predator_home"]:
        ax.plot(px, py, "D", ms=max(5, 180 / max(res["width"], res["height"])),
                color="#7048e8", mec="white", mew=0.8, zorder=6)
    ax.set_title("map  (%d x %d)" % (width, height))
    plt.show()


def _figsize(res):
    W, H = res["width"], res["height"]
    s = 6.5 / max(W, H)
    return (max(4, W * s + 0.6), max(4, H * s + 0.6))


def _draw_base(ax, res):
    W, H = res["width"], res["height"]
    img = np.ones((H, W, 4))
    img[res["blocked"]] = list(to_rgb("#495057")) + [1]
    ax.imshow(img, origin="lower", extent=(-.5, W - .5, -.5, H - .5), zorder=0,
              interpolation="nearest")
    ax.set_xticks(np.arange(-.5, W, 1), minor=True)
    ax.set_yticks(np.arange(-.5, H, 1), minor=True)
    ax.grid(which="minor", color="#e9ecef", lw=0.5, zorder=1)
    step = 5 if max(W, H) > 12 else 1
    ax.set_xticks(range(0, W, step))
    ax.set_yticks(range(0, H, step))
    ax.tick_params(which="minor", length=0)
    ax.tick_params(labelsize=8)
    ax.set_xlim(-.5, W - .5)
    ax.set_ylim(-.5, H - .5)
    ax.set_aspect("equal")
    # 餌場
    fimg = np.zeros((H, W, 4))
    fimg[res["food_cells"]] = list(to_rgb("#2f9e44")) + [1.0]
    food_im = ax.imshow(fimg, origin="lower", extent=(-.5, W - .5, -.5, H - .5),
                        zorder=3, interpolation="nearest")
    # 巣
    nx, ny = res["nest"]
    ax.add_patch(plt.Rectangle((nx - .5, ny - .5), 1, 1, color="#5c3d2e", zorder=4))
    ax.text(nx, ny + 0.9, "nest", ha="center", va="bottom", fontsize=8,
            color="#5c3d2e", zorder=7, fontweight="bold",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
    for k, f in enumerate(res["foods"]):
        ax.text(f[0], f[1] - 1.9, "food%d" % (k + 1) if len(res["foods"]) > 1 else "food",
                ha="center", va="top", fontsize=8, color="#2b8a3e", zorder=7,
                fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
    return food_im


def show(res, every=None, speed=1.0):
    """シミュレーション結果をアニメーションで表示する。
    黒い点 = 餌を探しているアリ、赤い点 = 餌を運んでいるアリ、
    オレンジの濃さ = フェロモンの量、緑 = 餌場（薄くなったら残りわずか）、茶色 = 巣"""
    if res is None:
        print("表示できる結果がありません（上のセルでエラーが出ていないか確認してください）")
        return None
    T = len(res["step"])
    try:
        if every is not None:
            every = _int("every", "表示の間隔", every, 1, 10 ** 7)
        speed = _num("speed", "再生の速さ", speed, 0.01, 100)
    except InputError as e:
        _report(e)
        return None
    if every is None:
        every = max(1, -(-T // 120))
    frames = list(range(0, T, every))
    if frames[-1] != T - 1:
        frames.append(T - 1)
    W, H = res["width"], res["height"]

    # フェロモンの見え方：全期間を通した濃さの上位 2 % を「真っ濃い」とする
    allt = np.concatenate([t[t > 1e-6] for t in res["tau"][::max(1, T // 40)]] + [np.array([1e-3])])
    vmax = max(np.percentile(allt, 98), 1e-3)
    orange = np.array(to_rgb("#f76707"))

    fig, ax = plt.subplots(figsize=_figsize(res))
    food_im = _draw_base(ax, res)
    pimg = np.zeros((H, W, 4))
    pimg[..., :3] = orange
    ph = ax.imshow(pimg, origin="lower", extent=(-.5, W - .5, -.5, H - .5), zorder=2,
                   interpolation="nearest")
    ms = max(2.5, 140 / max(W, H))
    ants_s, = ax.plot([], [], "o", ms=ms, color="#212529", zorder=5, mec="white", mew=0.5)
    ants_c, = ax.plot([], [], "o", ms=ms * 1.15, color="#e03131", zorder=6, mec="white", mew=0.5)
    ants_d, = ax.plot([], [], "x", ms=ms * 0.9, color="#868e96", zorder=5, mew=1.5)
    ants_e, = ax.plot([], [], "x", ms=ms * 0.9, color="#c92a2a", zorder=5, mew=1.5)
    preds, = ax.plot([], [], "D", ms=ms * 1.6, color="#7048e8", zorder=7, mec="white", mew=0.8)
    preds_h, = ax.plot([], [], "D", ms=ms * 1.6, color="#e64980", zorder=7, mec="white", mew=0.8)
    preds_f, = ax.plot([], [], "D", ms=ms * 1.6, color="#b197fc", zorder=7, mec="white", mew=0.8)
    has_pred = len(res.get("predator_home", ())) > 0
    has_life = res.get("lifespan") is not None or has_pred
    dimg = np.zeros((H, W, 4))
    dimg[res["door"]] = list(to_rgb("#a9713a")) + [1.0]
    door_im = ax.imshow(dimg, origin="lower", extent=(-.5, W - .5, -.5, H - .5),
                        zorder=3, interpolation="nearest")
    title = ax.set_title("step 0000    food collected: 000    alive: 00/00", fontsize=10)
    food_cells = res["food_cells"]
    food_id = res["food_id"]
    init_amount = [f for f in res["food_left"][0]]

    def update(k):
        t = frames[k]
        a = np.clip(np.sqrt(res["tau"][t] / vmax), 0, 1) * 0.9
        pimg[..., 3] = a
        ph.set_data(pimg)
        A = res["ants"][t]
        act = res["active"][t]
        car = res["carry"][t]
        s = act & ~car
        c = act & car
        ants_s.set_data(A[s, 0], A[s, 1])
        ants_c.set_data(A[c, 0], A[c, 1])
        dd = res["dead"][t]
        if has_pred:
            ee = res["eaten"][t]
            ants_d.set_data(A[dd & ~ee, 0], A[dd & ~ee, 1])
            ants_e.set_data(A[ee, 0], A[ee, 1])
            P = res["predators"][t]
            hg = res["pred_hungry"][t] if "pred_hungry" in res else np.zeros(len(P), bool)
            fl = res["pred_full"][t] if "pred_full" in res else np.zeros(len(P), bool)
            hg = hg & ~fl
            preds.set_data(P[~hg & ~fl, 0], P[~hg & ~fl, 1])
            preds_h.set_data(P[hg, 0], P[hg, 1])
            preds_f.set_data(P[fl, 0], P[fl, 1])
        else:
            ants_d.set_data(A[dd, 0], A[dd, 1])
        # 餌の残り
        fimg = np.zeros((H, W, 4))
        for j, left in enumerate(res["food_left"][t]):
            if init_amount[j] is None:
                alpha_f = 1.0
            else:
                alpha_f = 0.15 + 0.85 * (left / init_amount[j]) if left > 0 else 0.0
            m = food_id == j
            fimg[m] = list(to_rgb("#2f9e44")) + [alpha_f]
        food_im.set_data(fimg)
        door_im.set_visible(res["door_closed"][t])
        txt = "step %d    food collected: %d" % (res["step"][t], res["collected"][t])
        if has_life:
            txt += "    alive: %d/%d" % (res["n_ants"] - int(dd.sum()), res["n_ants"])
        title.set_text(txt)
        return ph, ants_s, ants_c, ants_d, ants_e, preds, preds_h, preds_f, food_im, door_im

    fig.tight_layout()
    anim = animation.FuncAnimation(fig, update, frames=len(frames),
                                   interval=int(90 / speed))
    plt.close(fig)
    if HTML is None:
        return anim
    with matplotlib.rc_context({"savefig.dpi": 80}):
        return HTML(anim.to_jshtml(default_mode="once"))


# ---------------------------------------------------------------------------
# パラメータ調整チャレンジ
# ---------------------------------------------------------------------------
CHALLENGES = {
    1: dict(
        title="行列をつくれ",
        story="巣と餌の間に、できるだけ太い行列を作って、たくさん餌を運ぼう。",
        world=dict(nest=(3, 10), foods=[(16, 10)], steps=400),
        seeds=(0, 1, 2),
        goal="3回の平均で、400 ステップの間に餌を 250 個以上運ぶ",
        need_food=250, max_len=None, min_alive=None),
    2: dict(
        title="近道に乗り換えろ",
        story="最初は壁の上を回る遠回りの道しかない。300 ステップ目に下の扉（こげ茶）が開いて"
              "近道ができる。古い行列を捨てて、近道に乗り換えよう。",
        world=dict(nest=(2, 10), foods=[(18, 10)], walls=wall(9, 8, 11, 18),
                   door=wall(9, 0, 11, 7), door_open_at=300, steps=1200),
        seeds=(0, 1, 2),
        goal="3回の平均で、最後の 200 ステップに帰ったアリの道の長さが 24 マス以下、"
             "かつ運んだ餌が 150 個以上",
        need_food=150, max_len=24.0, min_alive=None),
    3: dict(
        title="寿命つきの引っ越し",
        world=dict(nest=(3, 10), foods=[(9, 15, 40), (17, 3)], steps=800, lifespan=150),
        seeds=(0, 1, 2, 3, 4),
        goal="5回の平均で、生き残ったアリが 12 匹以上（30 匹中）、かつ運んだ餌が 180 個以上",
        need_food=180, max_len=None, min_alive=12),
    4: dict(
        title="捕食者をかわせ",
        story="巣と餌を結ぶ道の少し上に、捕食者（◆）がすんでいる。捕食者は1ステップに2マス動き、"
              "なわばり（すみかから4マス以内）を歩き回って、3マス以内にアリを見つけると追いかけて食べる。"
              "食べると20ステップは満腹（薄紫）でゆっくり歩くだけだが、30ステップ食べられないと"
              "腹ぺこ（ピンク）になって、なわばりを出てマップ中を探し回る（120ステップ食べられないと餓死）。"
              "餌を運びながら、できるだけ多くのアリを生き残らせよう。",
        world=dict(nest=(3, 10), foods=[(16, 10)], steps=400, predators=[(10, 14)],
                   predator_speed=2, predator_sight=3, predator_range=4, predator_rest=20,
                   predator_hungry=30, predator_starve=120),
        seeds=(0, 1, 2, 3, 4),
        goal="5回の平均で、生き残ったアリが 12 匹以上（30 匹中）、かつ運んだ餌が 100 個以上",
        need_food=100, max_len=None, min_alive=12),
}


PREDATOR_KEYS = ("predators", "predator_speed", "predator_sight", "predator_range",
                 "predator_rest", "predator_hungry", "predator_starve")


def _stage_world(stage, predator_settings):
    """ステージのマップに、捕食者の設定（predators=3 など）を上書きしたものを返す。"""
    bad = [k for k in predator_settings if k not in PREDATOR_KEYS]
    if bad:
        raise InputError("変えられるのは %s だけです（入力: %s）" % (", ".join(PREDATOR_KEYS), ", ".join(bad)))
    w = dict(CHALLENGES[stage]["world"])
    w.update(predator_settings)
    return w


def challenge_map(stage, **predator_settings):
    """チャレンジのステージのマップと、クリア条件を表示する。
    predators=3 などで捕食者の設定を変えたマップも見られる（challenge() と同じ書き方）。"""
    if stage not in CHALLENGES:
        _report(InputError("ステージ（stage）は %s のどれかにしてください（入力: %r）"
                           % (", ".join(map(str, CHALLENGES)), stage)))
        return
    c = CHALLENGES[stage]
    try:
        w = _stage_world(stage, predator_settings)
    except InputError as e:
        _report(e)
        return
    print("===== ステージ%d「%s」 =====" % (stage, c["title"]))
    if c.get("story"):
        print(c["story"])
    if predator_settings:
        print("捕食者の設定を変更: " + ", ".join("%s=%r" % kv for kv in predator_settings.items()))
    print("クリア条件: " + c["goal"])
    w.pop("steps")
    w.pop("door_open_at", None)
    w.pop("lifespan", None)
    for key in ("predator_speed", "predator_sight", "predator_range", "predator_rest",
                "predator_hungry", "predator_starve"):
        w.pop(key, None)
    show_map(**w)


def challenge(stage, evaporation, alpha, explore, animation=True, speed = 1.0, every=None,
              **predator_settings):
    """チャレンジに挑戦する。変えられるのは evaporation, alpha, explore の3つだけ。
    マップ・アリの数（30匹）・ステップ数は決まっています。
    捕食者の設定は引数で変えられる（どのステージでも可）:
      predators=3（数）または predators=[(10, 14), (12, 5)]（すみかの座標）,
      predator_speed, predator_sight, predator_range, predator_rest,
      predator_hungry, predator_starve"""
    if stage not in CHALLENGES:
        _report(InputError("ステージ（stage）は %s のどれかにしてください（入力: %r）"
                           % (", ".join(map(str, CHALLENGES)), stage)))
        return None
    c = CHALLENGES[stage]
    try:
        world = _stage_world(stage, predator_settings)
    except InputError as e:
        _report(e)
        return None
    print("===== ステージ%d「%s」 =====" % (stage, c["title"]))
    print("設定: evaporation=%s, alpha=%s, explore=%s" % (evaporation, alpha, explore))
    if predator_settings:
        print("捕食者の設定を変更: " + ", ".join("%s=%r" % kv for kv in predator_settings.items()))
    print("クリア条件: " + c["goal"])
    foods_n, lens, alive, first = [], [], [], None
    steps = c["world"]["steps"]
    for k, sd in enumerate(c["seeds"]):
        r = simulate(evaporation=evaporation, alpha=alpha, explore=explore, seed=sd,
                     n_ants=30, verbose=False, **world)
        if r is None:
            return None
        if first is None:
            first = r
        L = [l for (t, l) in r["trips"] if t > steps - 200]
        mean_len = float(np.mean(L)) if L else float("inf")
        foods_n.append(r["collected"][-1])
        lens.append(mean_len)
        alive.append(r["alive"])
        line = "  %d回目: 餌 %3d 個" % (k + 1, r["collected"][-1])
        if c["max_len"] is not None:
            line += "、道の長さ %s マス" % ("%.1f" % mean_len if L else "（帰ったアリなし）")
        if c["min_alive"] is not None:
            line += "、生き残り %2d 匹" % r["alive"]
        print(line)
    avg_food = float(np.mean(foods_n))
    ok = avg_food >= c["need_food"]
    msg = "  平均: 餌 %.0f 個" % avg_food
    if c["max_len"] is not None:
        avg_len = float(np.mean(lens))
        ok = ok and avg_len <= c["max_len"]
        msg += "、道の長さ %.1f マス" % avg_len
    if c["min_alive"] is not None:
        avg_alive = float(np.mean(alive))
        ok = ok and avg_alive >= c["min_alive"]
        msg += "、生き残り %.1f 匹" % avg_alive
    print(msg)
    if ok:
        print("\n  ★★★ ステージ%d クリア！ ★★★" % stage)
        if stage < len(CHALLENGES):
            print("  次は ステージ%d に挑戦しよう。" % (stage + 1))
        else:
            print("  全ステージ制覇！ ")
    else:
        print("\n  … まだクリアならず。")
    if animation:
        print("（下のアニメーションは 1回目 の様子です）")
        return show(first, every=max(1, -(-len(first["step"]) // 120)), speed=speed)
    return None
