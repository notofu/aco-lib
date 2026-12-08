# -*- coding: utf-8 -*-
"""
aco_grid : アリの餌集め（グリッド版アントコロニー）演習用ライブラリ

  simulate()  : アリの餌集めをシミュレーションする
  show()      : 各アリの位置とフェロモンの濃さをアニメーション表示
  show_map()  : 巣・餌・壁の配置だけを確認する
  wall()      : 長方形の壁を作る
  choice_probabilities() : 次のマスを選ぶ確率を計算する（手計算の答え合わせ用）
  （マップ・アリ・捕食者・クリア条件などは、すべて show() の引数で決める）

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
  1マス動くごとに、自分のまわり（predator_sight=1 なら周りの 3×3 = 9 マス）を見て、
  アリがいればそちらへ動き（斜めにも動ける）、いなければランダムに動く。
  アリのいるマスに入って、そのアリを一発で倒す（倒されたアリは赤い × で表示）。
  巣と、巣のまわり 8 マスには入らない（巣の前で待ち伏せはしない）。
  アリが捕食者を上下から、または左右から挟むと、捕食者の体力が 1 減る。
  体力（predator_hp）が 0 になると捕食者は倒れて消える。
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
             predators=(), predator_speed=1, predator_sight=1, predator_range=None,
             predator_hungry=None, predator_lifespan=None, predator_hp=3):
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
    predator_sight : 捕食者が見える範囲。1 なら自分のまわり 3×3 マス、2 なら 5×5 マス
    predator_range : 捕食者が動ける範囲（すみかからのマス数）。None ならマップ全体
    predator_hungry: （predator_range を指定したときだけ使う）最後に食べてからこのステップ数が
                     たつと「腹ぺこ」になり、動ける範囲を出てマップ全体を歩き回る
    predator_lifespan: 捕食者の寿命。このステップ数がたつと消える（None なら消えない）
    predator_hp    : 捕食者の体力。アリに上下か左右から挟まれるたびに 1 減り、0 で倒れる
                     （None なら倒れない）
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
        if predator_hungry is not None:
            predator_hungry = _int("predator_hungry", "捕食者が腹ぺこになるまでのステップ数",
                                   predator_hungry, 0, 10 ** 7)
        if predator_lifespan is not None:
            predator_lifespan = _int("predator_lifespan", "捕食者の寿命", predator_lifespan, 0, 10 ** 7)
        if predator_hp is not None:
            predator_hp = _int("predator_hp", "捕食者の体力", predator_hp, 1, 10 ** 7)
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
        if (not (0 <= x < W and 0 <= y < H) or blocked[y, x]
                or (abs(x - nest[0]) <= 1 and abs(y - nest[1]) <= 1)):
            _report(InputError("捕食者のすみか %r は、マップの中の、壁でも巣のまわり（3×3）でもない"
                               "マスにしてください" % ((x, y),)))
            return None
        pred_home.append((x, y))
    pred_pos = list(pred_home)
    no_go = {(nest[0] + dx, nest[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}  # 巣とまわり8マス
    territory = []                       # 捕食者ごとの動ける範囲（マスの集合）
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
                        and n not in no_go and n not in dist):
                    dist[n] = dist[c] + 1
                    q.append(n)
        territory.append(set(dist))
    pred_heading = [0] * len(pred_home)
    pred_rng = np.random.default_rng([seed, 7])   # 捕食者用の乱数（アリの動きの乱数とは別）
    pred_hunger = [0] * len(pred_home)            # 最後に食べてからのステップ数
    pred_hp = [predator_hp] * len(pred_home)      # 体力（None = 倒れない）
    pred_alive = [True] * len(pred_home)
    everywhere = {(x, y) for y in range(H) for x in range(W)
                  if not blocked[y, x] and (x, y) not in no_go}
    eaten = [False] * n_ants

    hist = {"step": [], "tau": [], "ants": [], "carry": [], "active": [],
            "collected": [], "food_left": [], "door_closed": [], "dead": [],
            "predators": [], "eaten": [], "pred_hungry": []}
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
        if predator_lifespan is not None and t >= predator_lifespan:
            P[:] = np.nan                                  # 寿命で消えた捕食者は表示しない
        P[~np.array(pred_alive, bool).reshape(-1)] = np.nan   # 倒された捕食者も表示しない
        hist["predators"].append(P)
        hist["pred_hungry"].append(np.array([is_hungry(k) for k in range(len(pred_pos))], bool))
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
            pred_hunger[k] = 0
        return ate

    def predator_step(k):
        """捕食者 k を1マス動かす：まわりにアリが見えればそちらへ、いなければランダムに。"""
        start = pred_pos[k]
        hungry = is_hungry(k)
        area = everywhere if (hungry or predator_range is None) else territory[k]
        if predator_range is not None and not hungry and start not in area:
            # 動ける範囲の外にいる → すみかへ戻る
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
            if pred_home[k] in prev:
                c = pred_home[k]
                while prev[c] != start:
                    c = prev[c]
                pred_pos[k] = c
            return
        # まわりを見る（チェビシェフ距離 predator_sight 以内）
        seen = [pos[i] for i in range(n_ants) if active[i] and pos[i] in area
                and max(abs(pos[i][0] - start[0]), abs(pos[i][1] - start[1])) <= predator_sight]
        if seen:
            d0 = min(max(abs(p[0] - start[0]), abs(p[1] - start[1])) for p in seen)
            near = [p for p in seen if max(abs(p[0] - start[0]), abs(p[1] - start[1])) == d0]
            tx, ty = near[int(pred_rng.integers(len(near)))]
            sx = (tx > start[0]) - (tx < start[0])
            sy = (ty > start[1]) - (ty < start[1])
            for mx, my in ((sx, sy), (sx, 0), (0, sy)):
                n = (start[0] + mx, start[1] + my)
                if (mx or my) and n in area:
                    pred_pos[k] = n
                    return
        # ランダムに動く（斜めもあり）
        opts = [(start[0] + dx, start[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                if (dx or dy) and (start[0] + dx, start[1] + dy) in area]
        if opts:
            pred_pos[k] = opts[int(pred_rng.integers(len(opts)))]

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
        # アリが捕食者を上下か左右から挟んでいたら、体力が減る
        if predator_hp is not None and pred_home:
            ant_cells = {pos[i] for i in range(n_ants) if active[i]}
            for k in range(len(pred_pos)):
                if not pred_alive[k]:
                    continue
                x, y = pred_pos[k]
                if ((x, y + 1) in ant_cells and (x, y - 1) in ant_cells) or \
                        ((x + 1, y) in ant_cells and (x - 1, y) in ant_cells):
                    pred_hp[k] -= 1
                    if pred_hp[k] <= 0:
                        pred_alive[k] = False
        # 捕食者が動いて、アリを倒す（寿命が来たら何もしない）
        for k in range(len(pred_pos) if predator_lifespan is None or t < predator_lifespan else 0):
            if not pred_alive[k]:
                continue
            pred_hunger[k] += 1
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
               predator_home=pred_home, predators_killed=len(pred_home) - sum(pred_alive),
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
            print("捕食者に倒されたアリ: %d 匹" % sum(eaten))
            if predator_hp is not None:
                print("アリが倒した捕食者: %d 匹 / %d 匹" % (len(pred_home) - sum(pred_alive), len(pred_home)))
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


_JS_TEMPLATE = r"""
<div id="%(uid)s" style="font-family:sans-serif;display:inline-block">
  <div class="ttl" style="font-size:13px;margin:2px 0 4px 28px;white-space:pre"></div>
  <canvas width="%(cw)d" height="%(ch)d" style="display:block"></canvas>
  <div style="margin:4px 0 0 28px;font-size:13px;display:flex;align-items:center;gap:6px">
    <button class="rs" title="最初から">⏮</button>
    <button class="pp" title="再生／一時停止" style="width:34px">⏸</button>
    <button class="st" title="1コマ進む">⏭</button>
    <input class="sl" type="range" min="0" value="0" style="width:%(slw)dpx">
    <span class="fr"></span>
  </div>
</div>
<script>
(function(){
const D = %(data)s;
const root = document.getElementById("%(uid)s");
const cv = root.querySelector("canvas"), ctx = cv.getContext("2d");
const ttl = root.querySelector(".ttl"), sl = root.querySelector(".sl"), fr = root.querySelector(".fr");
const pp = root.querySelector(".pp");
function b64(s){const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return a;}
const W=D.W,H=D.H,C=D.cell,M=D.margin,N=D.n_frames,NA=D.n_ants,NP=D.n_pred;
const tau=b64(D.tau), ants=b64(D.ants), preds=b64(D.preds), food=b64(D.food);
const blocked=b64(D.blocked), door=b64(D.door), fid=b64(D.food_id);
sl.max=N-1;
const X=x=>M+x*C, Y=y=>(H-1-y)*C;
// 動かない部分（壁・方眼・目盛り）は先に描いておく
const bg=document.createElement("canvas");bg.width=cv.width;bg.height=cv.height;
{const g=bg.getContext("2d");g.fillStyle="#fff";g.fillRect(0,0,bg.width,bg.height);
 for(let y=0;y<H;y++)for(let x=0;x<W;x++)if(blocked[y*W+x]){g.fillStyle="#495057";g.fillRect(X(x),Y(y),C,C);}
 g.strokeStyle="#e9ecef";g.lineWidth=0.5;g.beginPath();
 for(let x=0;x<=W;x++){g.moveTo(X(x),0);g.lineTo(X(x),H*C);}
 for(let y=0;y<=H;y++){g.moveTo(M,y*C);g.lineTo(M+W*C,y*C);}g.stroke();
 g.strokeStyle="#333";g.lineWidth=1;g.strokeRect(M,0,W*C,H*C);
 g.fillStyle="#333";g.font="11px sans-serif";const step=Math.max(W,H)>12?5:1;
 g.textAlign="center";g.textBaseline="top";for(let x=0;x<W;x+=step)g.fillText(x,X(x)+C/2,H*C+3);
 g.textAlign="right";g.textBaseline="middle";for(let y=0;y<H;y+=step)g.fillText(y,M-4,Y(y)+C/2);}
function label(t,x,y,col,top){ctx.font="bold 11px sans-serif";ctx.textAlign="center";
 ctx.textBaseline=top?"top":"bottom";const w=ctx.measureText(t).width+4;
 ctx.fillStyle="rgba(255,255,255,0.8)";ctx.fillRect(x-w/2,top?y:y-13,w,13);ctx.fillStyle=col;ctx.fillText(t,x,y);}
function draw(k){
 ctx.drawImage(bg,0,0);
 const off=k*W*H;
 for(let i=0;i<W*H;i++){const a=tau[off+i];if(a){const x=i%%W,y=(i/W)|0;
  ctx.fillStyle="rgba(247,103,7,"+(a/255)+")";ctx.fillRect(X(x),Y(y),C,C);}}
 for(let i=0;i<W*H;i++){const f=fid[i];if(f){const a=food[k*D.n_food+f-1];if(a){const x=i%%W,y=(i/W)|0;
  ctx.fillStyle="rgba(47,158,68,"+(a/255)+")";ctx.fillRect(X(x),Y(y),C,C);}}}
 if(D.door_closed[k])for(let i=0;i<W*H;i++)if(door[i]){const x=i%%W,y=(i/W)|0;ctx.fillStyle="#a9713a";ctx.fillRect(X(x),Y(y),C,C);}
 ctx.fillStyle="#5c3d2e";ctx.fillRect(X(D.nest[0]),Y(D.nest[1]),C,C);
 const r=Math.max(2.5,C*0.22);
 for(let i=0;i<NA;i++){const o=(k*NA+i)*3,s=ants[o+2];if(!s)continue;
  const cx=X(ants[o])+C/2,cy=Y(ants[o+1])+C/2;
  if(s>=3){ctx.strokeStyle=s==4?"#c92a2a":"#868e96";ctx.lineWidth=2;const q=r*0.9;
   ctx.beginPath();ctx.moveTo(cx-q,cy-q);ctx.lineTo(cx+q,cy+q);ctx.moveTo(cx+q,cy-q);ctx.lineTo(cx-q,cy+q);ctx.stroke();continue;}
  ctx.beginPath();ctx.arc(cx,cy,s==2?r*1.15:r,0,6.2832);ctx.fillStyle=s==2?"#e03131":"#212529";ctx.fill();
  ctx.strokeStyle="#fff";ctx.lineWidth=0.8;ctx.stroke();}
 for(let j=0;j<NP;j++){const o=(k*NP+j)*3;if(preds[o+2]==255)continue;
  const cx=X(preds[o])+C/2,cy=Y(preds[o+1])+C/2,q=Math.max(4,C*0.45);
  ctx.beginPath();ctx.moveTo(cx,cy-q);ctx.lineTo(cx+q,cy);ctx.lineTo(cx,cy+q);ctx.lineTo(cx-q,cy);ctx.closePath();
  ctx.fillStyle=preds[o+2]==1?"#e64980":"#7048e8";ctx.fill();ctx.strokeStyle="#fff";ctx.lineWidth=1.2;ctx.stroke();}
 label("nest",X(D.nest[0])+C/2,Y(D.nest[1])-2,"#5c3d2e",false);
 D.food_labels.forEach(f=>label(f[2],X(f[0])+C/2,Y(f[1])+C*1.6,"#2b8a3e",true));
 let t="step "+D.step[k]+"    food collected: "+D.collected[k];
 if(D.has_life)t+="    alive: "+D.alive[k]+"/"+NA;
 ttl.textContent=t;sl.value=k;fr.textContent=(k+1)+" / "+N;
}
let k=0,timer=null;
function stop(){if(timer){clearInterval(timer);timer=null;}pp.textContent="▶";}
function play(){if(k>=N-1)k=0;stop();pp.textContent="⏸";
 timer=setInterval(()=>{if(k>=N-1){stop();return;}k++;draw(k);},D.interval);}
pp.onclick=()=>{timer?stop():play();};
root.querySelector(".rs").onclick=()=>{stop();k=0;draw(k);};
root.querySelector(".st").onclick=()=>{stop();if(k<N-1)k++;draw(k);};
sl.oninput=()=>{stop();k=+sl.value;draw(k);};
draw(0);play();
})();
</script>
"""


def _show_result(res, every=None, speed=1.0):
    """シミュレーション結果をアニメーションで表示する（ブラウザで描くので速い）。
    黒い点 = 餌を探しているアリ、赤い点 = 餌を運んでいるアリ、
    オレンジの濃さ = フェロモンの量、緑 = 餌場（薄くなったら残りわずか）、茶色 = 巣
    （以前の matplotlib 版は show_mpl() で使える）"""
    if res is None:
        print("表示できる結果がありません（上のセルでエラーが出ていないか確認してください）")
        return None
    if res is None:
        print("表示できる結果がありません（上のセルでエラーが出ていないか確認してください）")
        return None
    if HTML is None:                      # Jupyter 以外では matplotlib 版を使う
        return show_mpl(res, every=every, speed=speed)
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
    n = res.get("n_ants", len(res["ants"][0]))
    import base64, json, uuid

    def b64(a):
        return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode("ascii")

    # フェロモン：全期間を通した濃さの上位 2 % を「真っ濃い」とする（matplotlib 版と同じ）
    allt = np.concatenate([t[t > 1e-6] for t in res["tau"][::max(1, T // 40)]] + [np.array([1e-3])])
    vmax = max(np.percentile(allt, 98), 1e-3)
    tau = np.stack([np.clip(np.sqrt(res["tau"][t] / vmax), 0, 1) * 0.9 * 255 for t in frames])
    # アリ：x, y, 状態（0 = まだ巣の中, 1 = 探している, 2 = 運んでいる, 3 = 寿命で死, 4 = 食べられた）
    ants = np.zeros((len(frames), n, 3), np.uint8)
    for j, t in enumerate(frames):
        A = np.rint(res["ants"][t]).astype(int)
        act, car, dd = res["active"][t], res["carry"][t], res["dead"][t]
        ee = res["eaten"][t] if "eaten" in res else np.zeros(n, bool)
        st = np.zeros(n, np.uint8)
        st[act & ~car] = 1
        st[act & car] = 2
        st[dd & ~ee] = 3
        st[ee] = 4
        ants[j, :, 0], ants[j, :, 1], ants[j, :, 2] = A[:, 0], A[:, 1], st
    # 捕食者：x, y, 状態（0 = ふつう, 1 = 腹ぺこ）
    m = len(res.get("predator_home", ()))
    preds = np.zeros((len(frames), m, 3), np.uint8)
    for j, t in enumerate(frames):
        if m == 0:
            break
        P = res["predators"][t]
        hg = res["pred_hungry"][t] if "pred_hungry" in res else np.zeros(m, bool)
        for q in range(m):
            if np.isnan(P[q, 0]):
                preds[j, q] = (0, 0, 255)
            else:
                preds[j, q] = (int(P[q, 0]), int(P[q, 1]), 1 if hg[q] else 0)
    # 餌場の濃さ（残りが減ると薄くなる）
    init_amount = list(res["food_left"][0])
    nf = len(init_amount)
    food = np.zeros((len(frames), max(nf, 1)), np.uint8)
    for j, t in enumerate(frames):
        for q, left in enumerate(res["food_left"][t]):
            a = 1.0 if init_amount[q] is None else (0.15 + 0.85 * left / init_amount[q] if left > 0 else 0.0)
            food[j, q] = int(round(a * 255))
    cell = max(8, min(30, 520 // max(W, H)))
    margin = 28
    data = dict(
        W=W, H=H, cell=cell, margin=margin, n_frames=len(frames), n_ants=n, n_pred=m,
        n_food=max(nf, 1), interval=int(90 / speed), nest=list(res["nest"]),
        has_life=bool(res.get("lifespan") is not None or m > 0),
        tau=b64(tau.round()), ants=b64(ants), preds=b64(preds), food=b64(food),
        blocked=b64(res["blocked"]), door=b64(res["door"]), food_id=b64(res["food_id"] + 1),
        door_closed=[int(res["door_closed"][t]) for t in frames],
        step=[int(res["step"][t]) for t in frames],
        collected=[int(res["collected"][t]) for t in frames],
        alive=[int(n - np.sum(res["dead"][t])) for t in frames],
        food_labels=[[int(f[0]), int(f[1] - 1), "food%d" % (q + 1) if nf > 1 else "food"]
                     for q, f in enumerate(res["foods"])],
    )
    html = _JS_TEMPLATE % dict(uid="aco_" + uuid.uuid4().hex, cw=margin + W * cell + 4,
                               ch=H * cell + 18, slw=max(120, W * cell - 190),
                               data=json.dumps(data))
    return HTML(html)


_SHOW_USAGE = """show() の使い方:
  aco.show()                                    標準のマップを見る
  aco.show(evaporation, alpha, explore)         そのパラメータで動かしてアニメーション
  aco.show(result.params)                       GA の結果の3つの値で動かす
  aco.show(result)                              GA の結果、または simulate() の結果を動かす
  後ろに付けられるもの:
    マップ・アリ・捕食者の設定  steps=800, n_ants=50, predators=3, foods=[(20, 5)] など
    クリア条件                  need_food=80, min_alive=12, max_len=24（付けると5回の平均で判定）
    動かす回数                  runs=5
    表示                        speed=0.5, every=1, seed=0, animation=False"""


def show(*args, every=None, speed=1.0, seed=0, runs=None, animation=True, **settings):
    """マップやアニメーションを表示する。渡したものを見て、することを決める。
      show()                              … マップを表示
      show(evaporation, alpha, explore)   … 動かしてアニメーション
      show(result.params) / show(result)  … GA の結果の値で動かす（result は simulate() の結果でもよい）
    クリア条件（need_food, min_alive, max_len）を付けると、5回動かして平均で判定する。
    runs   : 動かす回数（省略すると、クリア条件があれば 5、なければ 1）
    seed   : 乱数の種（何回目のシミュレーションか）。runs が2以上なら seed, seed+1, ... で動かす
    animation=False でアニメーションを出さない（結果の数字だけ）"""
    try:
        if args and args[0] is None:
            print("表示できる結果がありません（上のセルでエラーが出ていないか確認してください）")
            return None
        if args and isinstance(args[0], dict) and "best_params" in args[0]:   # GA の結果
            g = args[0]
            bp = g["best_params"]
            settings = dict(g["settings"].get("predator_settings", {}), **settings)
            args = (bp["evaporation"], bp["alpha"], bp["explore"]) + tuple(args[1:])
        if args and isinstance(args[0], dict):                          # simulate() の結果
            if settings:
                raise InputError("simulate() の結果には %s は付けられません（simulate() のほうに書いてください）"
                                 % ", ".join(settings))
            if len(args) > 3:
                raise InputError("引数が多すぎます\n" + _SHOW_USAGE)
            if len(args) >= 2:
                every = args[1]
            if len(args) == 3:
                speed = args[2]
            return _show_result(args[0], every=every, speed=speed)
        settings = dict(settings)
        args = _pop_named_params(args, settings)
        params = _parse_args(args)
        goal, world = _setup(settings)
        if runs is None:
            runs = DEFAULT_RUNS if _has_goal(goal) else 1
        runs = _int("runs", "動かす回数", runs, 1, 100)
        seed = _int("seed", "乱数の種", seed, 0, 10 ** 9)
    except InputError as e:
        _report(e)
        return None
    if settings:
        print(_settings_text(settings))
    if _has_goal(goal):
        print("クリア条件: " + _goal_text(goal, world, runs))
    if params is None:                                                 # マップだけ
        _map_only(world)
        return None
    evaporation, alpha, explore = params
    print("パラメータ: evaporation=%g, alpha=%g, explore=%g" % params)
    if runs == 1 and not _has_goal(goal):                               # 1回だけ、くわしく
        first = simulate(evaporation=evaporation, alpha=alpha, explore=explore, seed=seed,
                         record_every=1, verbose=True, **world)
        if first is None:
            return None
    else:                                                               # 何回か動かして平均
        first = _run_many(params, world, goal, runs, seed, animation)
        if first is None:
            return None
    if not animation:
        return None
    if runs > 1:
        print("（アニメーションは seed=%d の様子です）" % seed)
    return _show_result(first, every=every, speed=speed)


def _run_many(params, world, goal, runs, seed, animation):
    evaporation, alpha, explore = params
    steps = world["steps"]
    show_alive = goal["min_alive"] is not None or world.get("lifespan") is not None \
        or bool(world.get("predators"))
    foods_n, lens, alive, first = [], [], [], None
    for k in range(runs):
        r = simulate(evaporation=evaporation, alpha=alpha, explore=explore, seed=seed + k,
                     verbose=False, record_every=1 if (k == 0 and animation) else 10 ** 7, **world)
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
        if goal["max_len"] is not None:
            line += "、道の長さ %s マス" % ("%.1f" % mean_len if L else "（帰ったアリなし）")
        if show_alive:
            line += "、生き残り %2d 匹" % r["alive"]
        if r["predator_home"]:
            line += "、倒した捕食者 %d 匹" % r["predators_killed"]
        print(line)
    avg_food = float(np.mean(foods_n))
    ok = goal["need_food"] is None or avg_food >= goal["need_food"]
    msg = "  平均: 餌 %.1f 個" % avg_food
    if goal["max_len"] is not None:
        avg_len = float(np.mean(lens))
        ok = ok and avg_len <= goal["max_len"]
        msg += "、道の長さ %.1f マス" % avg_len
    if show_alive:
        avg_alive = float(np.mean(alive))
        if goal["min_alive"] is not None:
            ok = ok and avg_alive >= goal["min_alive"]
        msg += "、生き残り %.1f 匹" % avg_alive
    if runs > 1:
        print(msg)
    if _has_goal(goal):
        print("\n  ★★★ クリア！ ★★★" if ok else "\n  … まだクリアならず。")
    return first


def show_mpl(res, every=None, speed=1.0):
    """（matplotlib 版・遅い）シミュレーション結果をアニメーションで表示する。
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
            preds.set_data(P[~hg, 0], P[~hg, 1])
            preds_h.set_data(P[hg, 0], P[hg, 1])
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
        return ph, ants_s, ants_c, ants_d, ants_e, preds, preds_h, food_im, door_im

    fig.tight_layout()
    anim = animation.FuncAnimation(fig, update, frames=len(frames),
                                   interval=int(90 / speed))
    plt.close(fig)
    if HTML is None:
        return anim
    with matplotlib.rc_context({"savefig.dpi": 80}):
        return HTML(anim.to_jshtml(default_mode="once"))


# ---------------------------------------------------------------------------
# 設定（すべて show() などの引数で変えられる）
# ---------------------------------------------------------------------------
PREDATOR_KEYS = ("predators", "predator_speed", "predator_sight", "predator_range",
                 "predator_hungry", "predator_lifespan", "predator_hp")
SETTING_KEYS = ("steps", "n_ants", "lifespan", "width", "height", "nest", "foods", "food_size",
                "walls", "add_walls", "door", "door_open_at") + PREDATOR_KEYS
GOAL_KEYS = ("need_food", "min_alive", "max_len")       # クリア条件
DEFAULT_WORLD = dict(width=20, height=20, nest=(3, 10), foods=[(16, 10)], steps=400, n_ants=30)
DEFAULT_RUNS = 5                                       # クリア条件があるときに動かす回数
_GOAL_JP = {"need_food": "必要な餌の数", "min_alive": "必要な生き残りの数", "max_len": "道の長さの上限"}


def _setup(settings):
    """設定を (クリア条件, マップ) に分けて、チェックして返す。書かなかった設定は標準のまま。"""
    settings = dict(settings)
    goal = {k: None for k in GOAL_KEYS}
    for k in GOAL_KEYS:
        if k in settings:
            v = settings.pop(k)
            goal[k] = None if v is None else _num(k, _GOAL_JP[k], v, 0, 10 ** 7)
    bad = [k for k in settings if k not in SETTING_KEYS]
    if bad:
        raise InputError("書ける設定は %s だけです（入力: %s）"
                         % (", ".join(SETTING_KEYS + GOAL_KEYS), ", ".join(bad)))
    w = dict(DEFAULT_WORLD)
    w.update(settings)
    if "add_walls" in w:                    # 今の壁に足す
        extra = _point_list("add_walls", "足す壁", w.pop("add_walls"))
        w["walls"] = list(w.get("walls", [])) + [tuple(p) for p in extra]
    if w.get("door_open_at") is not None and not w.get("door"):
        raise InputError("door_open_at（扉が開くステップ）を使うときは、door（扉のマス）も書いてください")
    w["n_ants"] = _int("n_ants", "アリの数", w["n_ants"], 1, 1000)
    w["steps"] = _int("steps", "ステップ数", w["steps"], 1, 20000)
    if w.get("lifespan") is not None:
        w["lifespan"] = _int("lifespan", "寿命", w["lifespan"], 1, 10 ** 7)
    W = _int("width", "マップの幅", w.get("width", 20), 2, 100)
    H = _int("height", "マップの高さ", w.get("height", 20), 2, 100)
    nest_l = _point_list("nest", "巣の座標", w["nest"])
    if len(nest_l) != 1:
        raise InputError("巣の座標（nest）は (x, y) を1つだけ書いてください（入力: %r）" % (w["nest"],))
    foods_l = _point_list("foods", "餌場の座標", w["foods"], allow_amount=True)
    if not foods_l:
        raise InputError("餌場（foods）を1つ以上書いてください")
    w["nest"], w["foods"] = nest_l[0], foods_l
    pts = [("巣", nest_l[0])] + [("餌場", f[:2]) for f in foods_l]
    if not _is_num(w.get("predators", 0)):
        pts += [("捕食者のすみか", p) for p in _point_list("predators", "捕食者のすみか", w["predators"])]
    fs = w.get("food_size", 1)
    for f in foods_l:
        if abs(f[0] - nest_l[0][0]) <= fs and abs(f[1] - nest_l[0][1]) <= fs:
            raise InputError("巣 %r と餌場 %r が重なっています（餌場は中心から %d マスの広さ）。"
                             "もう少し離してください" % (tuple(nest_l[0]), tuple(f[:2]), fs))
    for name, (x, y) in pts:
        if not (0 <= x < W and 0 <= y < H):
            raise InputError("%s %r がマップ（%d × %d、x は 0〜%d、y は 0〜%d）の外に出てしまいます。"
                             "width / height を大きくしてください" % (name, (x, y), W, H, W - 1, H - 1))
    return goal, w


def _has_goal(goal):
    return any(v is not None for v in goal.values())


def _goal_text(goal, world, runs):
    parts = []
    if goal["min_alive"] is not None:
        parts.append("生き残ったアリが %g 匹以上（%d 匹中）" % (goal["min_alive"], world["n_ants"]))
    if goal["max_len"] is not None:
        parts.append("最後の 200 ステップに帰ったアリの道の長さが %g マス以下" % goal["max_len"])
    if goal["need_food"] is not None:
        parts.append("運んだ餌が %g 個以上" % goal["need_food"])
    if not parts:
        return "なし"
    return ("%d回の平均で、" % runs if runs > 1 else "") + "、かつ".join(parts)


def _settings_text(settings):
    def short(v):
        if isinstance(v, (list, tuple)) and len(v) > 4 and all(isinstance(p, (list, tuple)) for p in v):
            return "（%d マス）" % len(v)
        return repr(v)
    return "環境の設定: " + ", ".join("%s=%s" % (k, short(v)) for k, v in settings.items())


def _pop_named_params(args, settings):
    """evaporation=..., alpha=..., explore=... と名前を付けて渡されたら、順番の引数に直す。"""
    named = {k: settings.pop(k) for k in ("evaporation", "alpha", "explore") if k in settings}
    if not named:
        return args
    if args:
        raise InputError("evaporation, alpha, explore は、名前を付けて書くか順番に書くかの"
                         "どちらか一方にしてください")
    missing = [k for k in ("evaporation", "alpha", "explore") if k not in named]
    if missing:
        raise InputError("evaporation, alpha, explore の3つをそろえて書いてください（足りないもの: %s）"
                         % ", ".join(missing))
    return (named["evaporation"], named["alpha"], named["explore"])


def _parse_args(args):
    """show() などに渡されたものから (evaporation, alpha, explore) を取り出す。なければ None。"""
    args = tuple(args)
    if len(args) == 1 and isinstance(args[0], (tuple, list)) and len(args[0]) == 3:
        args = tuple(args[0])
    if len(args) == 0:
        return None
    if len(args) == 3 and all(_is_num(v) for v in args):
        return tuple(float(v) for v in args)
    raise InputError("渡したものが合いません（入力: %s）\n" % ", ".join(map(repr, args)) + _SHOW_USAGE)


def _map_only(world):
    keys = ("nest", "foods", "width", "height", "walls", "door", "food_size", "predators")
    show_map(**{k: world[k] for k in keys if k in world})
