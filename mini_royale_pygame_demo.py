"""
mini_royale_pygame_demo.py

一个极简“皇室战争风格”的图形化 Python demo：
- Pygame 窗口
- 1v1
- 双路地图、河道、桥
- 8 个 1 级单位
- 防御塔、圣水、卡牌栏
- 蓝方玩家点击出牌，红方简单规则 AI 自动出牌
- 单位自动移动、索敌、攻击
- 同时保留 MiniRoyaleEnv.reset()/step()/observe()，后续方便改成 Gym/PettingZoo harness

运行：
    pip install pygame
    python mini_royale_pygame_demo.py

操作：
    1-4 或点击底部手牌：选择当前 4 张手牌之一
    鼠标点击己方半场任意位置：部署选中的手牌，系统自动判断走左路/右路
    A：蓝方自动随机部署一次
    R：重开
    ESC：退出
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pygame

WIDTH, HEIGHT = 1000, 760
FPS = 60

ARENA_X, ARENA_Y = 130, 30
ARENA_W, ARENA_H = 740, 610
ARENA_BOTTOM = ARENA_Y + ARENA_H
ARENA_RIGHT = ARENA_X + ARENA_W

RIVER_Y = ARENA_Y + ARENA_H // 2 - 18
RIVER_H = 36

LEFT_LANE_X = ARENA_X + 225
RIGHT_LANE_X = ARENA_X + 515
LANE_X = {"left": LEFT_LANE_X, "right": RIGHT_LANE_X}

BLUE = "blue"
RED = "red"

CARD_BAR_Y = 660
MAX_TIME = 180.0

COLORS = {
    "bg": (26, 29, 33),
    "grass1": (122, 185, 74),
    "grass2": (130, 194, 80),
    "path": (154, 128, 78),
    "river": (40, 145, 210),
    "bridge": (160, 105, 55),
    "blue": (45, 130, 230),
    "red": (220, 55, 65),
    "tower": (150, 150, 150),
    "tower_dark": (90, 90, 90),
    "white": (240, 240, 240),
    "black": (10, 10, 10),
    "card": (50, 90, 130),
    "card_selected": (245, 210, 80),
    "elixir": (215, 55, 230),
    "hp_bg": (70, 70, 70),
    "hp": (70, 230, 80),
    "yellow": (245, 220, 80),
}


@dataclass(frozen=True)
class UnitSpec:
    name: str
    cost: int
    hp: float
    damage: float
    attack_cooldown: float
    attack_range: float
    speed: float
    size: int
    target_buildings_only: bool = False
    spawn_count: int = 1
    color: Tuple[int, int, int] = (230, 230, 230)


CARD_SPECS: List[UnitSpec] = [
    UnitSpec("Giant", cost=5, hp=1850, damage=115, attack_cooldown=1.5, attack_range=28, speed=42, size=28, target_buildings_only=True, color=(213, 155, 76)),
    UnitSpec("Archers", cost=3, hp=260, damage=55, attack_cooldown=1.1, attack_range=120, speed=58, size=16, spawn_count=2, color=(212, 64, 168)),
    UnitSpec("Knight", cost=3, hp=950, damage=95, attack_cooldown=1.0, attack_range=26, speed=55, size=22, color=(88, 107, 122)),
    UnitSpec("BabyDrg", cost=4, hp=1050, damage=105, attack_cooldown=1.2, attack_range=90, speed=60, size=25, color=(78, 198, 120)),
    UnitSpec("Musketeer", cost=4, hp=520, damage=150, attack_cooldown=1.4, attack_range=150, speed=50, size=18, color=(61, 79, 170)),
    UnitSpec("Bomber", cost=2, hp=300, damage=165, attack_cooldown=1.7, attack_range=95, speed=52, size=18, color=(45, 45, 45)),
    UnitSpec("Skeletons", cost=3, hp=80, damage=32, attack_cooldown=0.8, attack_range=22, speed=72, size=12, spawn_count=5, color=(235, 235, 235)),
    UnitSpec("MiniPekka", cost=4, hp=650, damage=260, attack_cooldown=1.4, attack_range=24, speed=65, size=20, color=(95, 135, 190)),
]


@dataclass
class Tower:
    owner: str
    kind: str
    x: float
    y: float
    hp: float
    max_hp: float
    damage: float
    attack_range: float
    attack_cooldown: float
    cooldown_left: float = 0.0

    @property
    def alive(self) -> bool:
        return self.hp > 0


@dataclass
class Unit:
    uid: int
    owner: str
    card_id: int
    lane: str
    x: float
    y: float
    hp: float
    max_hp: float
    damage: float
    attack_cooldown: float
    cooldown_left: float
    attack_range: float
    speed: float
    size: int
    target_buildings_only: bool
    name: str
    color: Tuple[int, int, int]

    @property
    def alive(self) -> bool:
        return self.hp > 0


@dataclass
class PlayerState:
    elixir: float = 5.0
    # deck_order 是开局随机洗好的 8 张卡顺序。
    # hand 永远只保存当前可选的 4 张手牌。
    # draw_queue 保存剩下的循环队列，draw_queue[0] 就是 UI 里可见的 next card。
    deck_order: List[int] = field(default_factory=list)
    hand: List[int] = field(default_factory=list)
    draw_queue: List[int] = field(default_factory=list)

    @property
    def next_card(self) -> Optional[int]:
        return self.draw_queue[0] if self.draw_queue else None


@dataclass
class DeployAction:
    player: str
    card_id: int
    x: float
    y: float


class MiniRoyaleEnv:
    """无 UI 游戏核心。之后做 training harness，主要接 reset/step/observe。"""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.next_uid = 1
        self.units: List[Unit] = []
        self.towers: List[Tower] = []
        self.players: Dict[str, PlayerState] = {}
        self.time_left = MAX_TIME
        self.done = False
        self.winner: Optional[str] = None
        self.last_tower_hp: Dict[str, float] = {}
        self.reset()

    def reset(self):
        self.next_uid = 1
        self.units = []
        self.time_left = MAX_TIME
        self.done = False
        self.winner = None
        self.players = {BLUE: self._new_player_state(), RED: self._new_player_state()}
        self.towers = [
            Tower(BLUE, "king", ARENA_X + ARENA_W / 2, ARENA_BOTTOM - 65, 5000, 5000, 120, 180, 1.1),
            Tower(BLUE, "left", LEFT_LANE_X, ARENA_BOTTOM - 160, 3050, 3050, 90, 155, 0.9),
            Tower(BLUE, "right", RIGHT_LANE_X, ARENA_BOTTOM - 160, 3050, 3050, 90, 155, 0.9),
            Tower(RED, "king", ARENA_X + ARENA_W / 2, ARENA_Y + 65, 5000, 5000, 120, 180, 1.1),
            Tower(RED, "left", LEFT_LANE_X, ARENA_Y + 160, 3050, 3050, 90, 155, 0.9),
            Tower(RED, "right", RIGHT_LANE_X, ARENA_Y + 160, 3050, 3050, 90, 155, 0.9),
        ]
        self.last_tower_hp = {BLUE: self.total_tower_hp(BLUE), RED: self.total_tower_hp(RED)}
        return self.observe()

    def _new_player_state(self) -> PlayerState:
        deck = list(range(len(CARD_SPECS)))
        self.rng.shuffle(deck)
        return PlayerState(
            elixir=5.0,
            deck_order=deck[:],
            hand=deck[:4],
            draw_queue=deck[4:],
        )

    def observe(self) -> Dict:
        return {
            "time_left": self.time_left,
            "blue_elixir": self.players[BLUE].elixir,
            "red_elixir": self.players[RED].elixir,
            "blue_hand": self.players[BLUE].hand[:],
            "red_hand": self.players[RED].hand[:],
            "blue_next_card": self.players[BLUE].next_card,
            "red_next_card": self.players[RED].next_card,
            "blue_draw_queue": self.players[BLUE].draw_queue[:],
            "red_draw_queue": self.players[RED].draw_queue[:],
            "units": [
                {"owner": u.owner, "card_id": u.card_id, "name": u.name, "lane": u.lane, "x": u.x, "y": u.y, "hp": u.hp, "max_hp": u.max_hp}
                for u in self.units if u.alive
            ],
            "towers": [
                {"owner": t.owner, "kind": t.kind, "x": t.x, "y": t.y, "hp": t.hp, "max_hp": t.max_hp}
                for t in self.towers
            ],
        }

    def total_tower_hp(self, owner: str) -> float:
        return sum(max(0.0, t.hp) for t in self.towers if t.owner == owner)

    def enemy(self, owner: str) -> str:
        return RED if owner == BLUE else BLUE

    def step(self, actions: Optional[List[DeployAction]] = None, dt: float = 1.0 / FPS):
        if self.done:
            return self.observe(), {BLUE: 0.0, RED: 0.0}, True, {"winner": self.winner}

        actions = actions or []
        for p in self.players.values():
            p.elixir = min(10.0, p.elixir + dt * 0.75)

        for a in actions:
            self.try_deploy(a.player, a.card_id, a.x, a.y)

        for u in self.units:
            u.cooldown_left = max(0.0, u.cooldown_left - dt)
        for t in self.towers:
            t.cooldown_left = max(0.0, t.cooldown_left - dt)

        for u in list(self.units):
            if u.alive:
                self._unit_ai(u, dt)

        for t in self.towers:
            if t.alive:
                self._tower_ai(t)

        self.units = [u for u in self.units if u.alive]
        self.time_left -= dt
        self._check_done()

        blue_hp_now = self.total_tower_hp(BLUE)
        red_hp_now = self.total_tower_hp(RED)
        reward_blue = (self.last_tower_hp[RED] - red_hp_now) * 0.01 - (self.last_tower_hp[BLUE] - blue_hp_now) * 0.01
        reward_red = -reward_blue

        if self.done:
            if self.winner == BLUE:
                reward_blue += 10.0
                reward_red -= 10.0
            elif self.winner == RED:
                reward_blue -= 10.0
                reward_red += 10.0

        self.last_tower_hp[BLUE] = blue_hp_now
        self.last_tower_hp[RED] = red_hp_now
        return self.observe(), {BLUE: reward_blue, RED: reward_red}, self.done, {"winner": self.winner}

    def try_deploy(self, player: str, card_id: int, x: float, y: float) -> bool:
        """
        åæ å¼ä¸çï¼
        - action ä¼ å¥å·ä½ x/yï¼èä¸æ¯åºå® lane
        - æ ¹æ®ä¸çç¹ç¦»å·¦æ¡¥/å³æ¡¥åªä¸ªæ´è¿ï¼èªå¨å³å®åä½èµ°åªä¸è·¯
        - è¿æ ·ä»¥åè®­ç»æ¶ action space å¯ä»¥æ¯ card_id + deploy_x + deploy_y
        """
        if self.done or not (0 <= card_id < len(CARD_SPECS)):
            return False

        # é¨ç½²åºåæ£æ¥ï¼èæ¹åªè½ä¸ååºï¼çº¢æ¹åªè½ä¸ååºã
        if not (ARENA_X <= x <= ARENA_RIGHT):
            return False
        if player == BLUE:
            if not (RIVER_Y + RIVER_H <= y <= ARENA_BOTTOM):
                return False
        elif player == RED:
            if not (ARENA_Y <= y <= RIVER_Y):
                return False
        else:
            return False

        spec = CARD_SPECS[card_id]
        pstate = self.players[player]

        # 关键规则：不是整套 8 张牌都能出，只能出当前 4 张 hand 里的牌。
        if card_id not in pstate.hand:
            return False

        if pstate.elixir < spec.cost:
            return False

        pstate.elixir -= spec.cost
        self._cycle_card_after_play(pstate, card_id)

        lane = self._infer_lane_from_deploy_x(x)
        base_x = float(x)
        base_y = float(y)

        if spec.spawn_count == 1:
            offsets = [(0, 0)]
        else:
            offsets = []
            for i in range(spec.spawn_count):
                ox = ((i % 3) - 1) * 18
                oy = (i // 3) * 16
                if player == RED:
                    oy = -oy
                offsets.append((ox, oy))

        for ox, oy in offsets:
            spawn_x = max(ARENA_X + 10, min(ARENA_RIGHT - 10, base_x + ox))
            spawn_y = max(ARENA_Y + 10, min(ARENA_BOTTOM - 10, base_y + oy))
            self.units.append(Unit(
                uid=self.next_uid,
                owner=player,
                card_id=card_id,
                lane=lane,
                x=spawn_x,
                y=spawn_y,
                hp=spec.hp,
                max_hp=spec.hp,
                damage=spec.damage,
                attack_cooldown=spec.attack_cooldown,
                cooldown_left=0.2,
                attack_range=spec.attack_range,
                speed=spec.speed,
                size=spec.size,
                target_buildings_only=spec.target_buildings_only,
                name=spec.name,
                color=spec.color,
            ))
            self.next_uid += 1
        return True

    def _cycle_card_after_play(self, pstate: PlayerState, played_card_id: int) -> None:
        """模拟 CR 的手牌循环：出一张手牌 -> 立刻从 draw_queue 抽下一张补位 -> 打出的牌放到队尾。"""
        if played_card_id not in pstate.hand:
            return
        slot = pstate.hand.index(played_card_id)
        if pstate.draw_queue:
            drawn_card = pstate.draw_queue.pop(0)
            pstate.hand[slot] = drawn_card
            pstate.draw_queue.append(played_card_id)
        else:
            # 理论上 8 张牌时不会发生；保底避免空队列报错。
            pstate.hand[slot] = played_card_id

    def _infer_lane_from_deploy_x(self, x: float) -> str:
        """æ ¹æ®é¨ç½²ç¹æ¨ªåæ å³å®èµ°å·¦æ¡¥è¿æ¯å³æ¡¥ã"""
        return "left" if abs(x - LEFT_LANE_X) <= abs(x - RIGHT_LANE_X) else "right"

    def _unit_ai(self, u: Unit, dt: float):
        target_unit = None if u.target_buildings_only else self._nearest_enemy_unit_in_range(u)
        target_tower = self._target_tower_for_unit(u)
        target = target_unit if target_unit is not None else target_tower
        if target is None:
            return
        dist = self._distance(u.x, u.y, target.x, target.y)
        if dist <= u.attack_range:
            if u.cooldown_left <= 0.0:
                target.hp -= u.damage
                u.cooldown_left = u.attack_cooldown
        else:
            self._move_towards(u, target.x, target.y, dt)

    def _tower_ai(self, t: Tower):
        target = None
        best_dist = 10**9
        for u in self.units:
            if u.owner == t.owner or not u.alive:
                continue
            dist = self._distance(t.x, t.y, u.x, u.y)
            if dist <= t.attack_range and dist < best_dist:
                target = u
                best_dist = dist
        if target is not None and t.cooldown_left <= 0.0:
            target.hp -= t.damage
            t.cooldown_left = t.attack_cooldown

    def _nearest_enemy_unit_in_range(self, u: Unit) -> Optional[Unit]:
        best = None
        best_dist = 10**9
        for other in self.units:
            if other.owner == u.owner or not other.alive:
                continue
            lane_bonus = 0 if other.lane == u.lane else 60
            dist = self._distance(u.x, u.y, other.x, other.y) + lane_bonus
            if dist < best_dist and dist <= u.attack_range:
                best = other
                best_dist = dist
        return best

    def _target_tower_for_unit(self, u: Unit) -> Optional[Tower]:
        enemy_owner = self.enemy(u.owner)
        lane_towers = [t for t in self.towers if t.owner == enemy_owner and t.kind == u.lane and t.alive]
        if lane_towers:
            return lane_towers[0]
        kings = [t for t in self.towers if t.owner == enemy_owner and t.kind == "king" and t.alive]
        return kings[0] if kings else None

    def _move_towards(self, u: Unit, tx: float, ty: float, dt: float):
        dx, dy = tx - u.x, ty - u.y
        dist = max(1e-6, math.hypot(dx, dy))
        step = u.speed * dt
        u.x += dx / dist * min(step, dist)
        u.y += dy / dist * min(step, dist)
        u.x += (LANE_X[u.lane] - u.x) * 0.02

    def _check_done(self):
        blue_king = any(t.owner == BLUE and t.kind == "king" and t.alive for t in self.towers)
        red_king = any(t.owner == RED and t.kind == "king" and t.alive for t in self.towers)
        if not blue_king:
            self.done = True
            self.winner = RED
            return
        if not red_king:
            self.done = True
            self.winner = BLUE
            return
        if self.time_left <= 0:
            self.done = True
            blue_hp = self.total_tower_hp(BLUE)
            red_hp = self.total_tower_hp(RED)
            self.winner = BLUE if blue_hp > red_hp else RED if red_hp > blue_hp else "draw"

    @staticmethod
    def _distance(x1, y1, x2, y2) -> float:
        return math.hypot(x1 - x2, y1 - y2)


class SimpleAI:
    def __init__(self):
        self.cooldown = 1.5

    def update(self, env: MiniRoyaleEnv, dt: float) -> Optional[DeployAction]:
        self.cooldown -= dt
        if self.cooldown > 0:
            return None
        self.cooldown = random.uniform(1.0, 2.2)
        affordable = [i for i in env.players[RED].hand if env.players[RED].elixir >= CARD_SPECS[i].cost]
        if not affordable:
            return None
        blue_units = [u for u in env.units if u.owner == BLUE and u.alive]
        lane = random.choice(blue_units).lane if blue_units and random.random() < 0.65 else random.choice(["left", "right"])
        x = LANE_X[lane] + random.uniform(-70, 70)
        y = ARENA_Y + random.uniform(125, 260)
        return DeployAction(RED, random.choice(affordable), x, y)


class MiniRoyalePygameApp:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Mini Royale Harness Demo - Pygame")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 18)
        self.big_font = pygame.font.SysFont("arial", 34, bold=True)
        self.mid_font = pygame.font.SysFont("arial", 24, bold=True)
        self.small_font = pygame.font.SysFont("arial", 14)
        self.env = MiniRoyaleEnv()
        self.ai = SimpleAI()
        self.selected_slot: Optional[int] = 0
        self.message = "Click one of your 4 hand cards / press 1-4, then deploy in your half."
        self.message_timer = 5.0

    def run(self):
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0
            actions: List[DeployAction] = []
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        self.env.reset()
                        self.ai = SimpleAI()
                        self.message = "Game restarted."
                        self.message_timer = 2.0
                    elif pygame.K_1 <= event.key <= pygame.K_4:
                        self.selected_slot = event.key - pygame.K_1
                    elif pygame.K_5 <= event.key <= pygame.K_8:
                        self.message = "Only the current 4 hand cards are playable."
                        self.message_timer = 1.6
                    elif event.key == pygame.K_a:
                        action = self._random_blue_action()
                        if action:
                            actions.append(action)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    maybe_action = self._handle_click(event.pos)
                    if maybe_action:
                        actions.append(maybe_action)
            ai_action = self.ai.update(self.env, dt)
            if ai_action:
                actions.append(ai_action)
            self.env.step(actions, dt)
            self.message_timer = max(0.0, self.message_timer - dt)
            self.draw()
        pygame.quit()

    def _handle_click(self, pos: Tuple[int, int]) -> Optional[DeployAction]:
        x, y = pos
        hand_slot = self._card_at_pos(x, y)
        if hand_slot is not None:
            self.selected_slot = hand_slot
            return None

        if self.selected_slot is None:
            self.message = "Select one of your 4 hand cards first."
            self.message_timer = 1.6
            return None

        if not (ARENA_X <= x <= ARENA_RIGHT and RIVER_Y + RIVER_H <= y <= ARENA_BOTTOM):
            self.message = "Blue can only deploy in bottom half."
            self.message_timer = 1.6
            return None

        blue_hand = self.env.players[BLUE].hand
        if not (0 <= self.selected_slot < len(blue_hand)):
            self.selected_slot = 0
            self.message = "Invalid hand slot."
            self.message_timer = 1.2
            return None

        card_id = blue_hand[self.selected_slot]
        lane = self.env._infer_lane_from_deploy_x(x)
        spec = CARD_SPECS[card_id]

        if self.env.players[BLUE].elixir < spec.cost:
            self.message = f"Not enough elixir for {spec.name}. Need {spec.cost}, have {self.env.players[BLUE].elixir:.1f}."
            self.message_timer = 1.6
            return None

        self.message = f"Blue deployed {spec.name} at ({x}, {y}); route = {lane}."
        self.message_timer = 1.4
        return DeployAction(BLUE, card_id, float(x), float(y))

    def _random_blue_action(self) -> Optional[DeployAction]:
        blue_hand = self.env.players[BLUE].hand
        affordable = [i for i in blue_hand if self.env.players[BLUE].elixir >= CARD_SPECS[i].cost]
        if not affordable:
            self.message = "No affordable card in current hand."
            self.message_timer = 1.2
            return None
        card_id = random.choice(affordable)
        lane = random.choice(["left", "right"])
        x = LANE_X[lane] + random.uniform(-85, 85)
        y = ARENA_BOTTOM - random.uniform(130, 265)
        return DeployAction(BLUE, card_id, x, y)

    def _card_at_pos(self, x: int, y: int) -> Optional[int]:
        start_x, card_w, card_h, gap = 265, 96, 72, 14
        for slot in range(4):
            rect = pygame.Rect(start_x + slot * (card_w + gap), CARD_BAR_Y, card_w, card_h)
            if rect.collidepoint(x, y):
                return slot
        return None

    def draw(self):
        self.screen.fill(COLORS["bg"])
        self._draw_side_panels()
        self._draw_arena()
        self._draw_towers()
        self._draw_units()
        self._draw_ui()
        pygame.display.flip()

    def _draw_side_panels(self):
        pygame.draw.rect(self.screen, (20, 22, 25), (0, 0, 120, HEIGHT))
        self.screen.blit(self.mid_font.render("Red AI", True, COLORS["red"]), (18, 45))
        self.screen.blit(self.mid_font.render("Blue You", True, COLORS["blue"]), (18, 555))
        self.screen.blit(self.font.render(f"HP {int(self.env.total_tower_hp(RED))}", True, COLORS["white"]), (18, 85))
        self.screen.blit(self.font.render(f"HP {int(self.env.total_tower_hp(BLUE))}", True, COLORS["white"]), (18, 595))

    def _draw_arena(self):
        tile = 40
        for yy in range(ARENA_Y, ARENA_BOTTOM, tile):
            for xx in range(ARENA_X, ARENA_RIGHT, tile):
                color = COLORS["grass1"] if ((xx // tile + yy // tile) % 2 == 0) else COLORS["grass2"]
                pygame.draw.rect(self.screen, color, (xx, yy, tile, tile))
        path_w = 44
        for lane_x in [LEFT_LANE_X, RIGHT_LANE_X]:
            pygame.draw.rect(self.screen, COLORS["path"], (lane_x - path_w // 2, ARENA_Y, path_w, ARENA_H))
        pygame.draw.rect(self.screen, COLORS["path"], (LEFT_LANE_X, ARENA_Y + 90, RIGHT_LANE_X - LEFT_LANE_X, path_w))
        pygame.draw.rect(self.screen, COLORS["path"], (LEFT_LANE_X, ARENA_BOTTOM - 110, RIGHT_LANE_X - LEFT_LANE_X, path_w))
        pygame.draw.rect(self.screen, COLORS["river"], (ARENA_X, RIVER_Y, ARENA_W, RIVER_H))
        for lane_x in [LEFT_LANE_X, RIGHT_LANE_X]:
            pygame.draw.rect(self.screen, COLORS["bridge"], (lane_x - 38, RIVER_Y - 8, 76, RIVER_H + 16))
            for i in range(4):
                pygame.draw.line(self.screen, (120, 75, 40), (lane_x - 36 + i * 24, RIVER_Y - 8), (lane_x - 36 + i * 24, RIVER_Y + RIVER_H + 8), 2)
        deploy_rect = pygame.Rect(ARENA_X, RIVER_Y + RIVER_H, ARENA_W, ARENA_BOTTOM - (RIVER_Y + RIVER_H))
        s = pygame.Surface((deploy_rect.w, deploy_rect.h), pygame.SRCALPHA)
        s.fill((30, 120, 255, 18))
        self.screen.blit(s, deploy_rect.topleft)
        pygame.draw.rect(self.screen, (80, 55, 30), (ARENA_X, ARENA_Y, ARENA_W, ARENA_H), 6)

    def _draw_towers(self):
        for t in self.env.towers:
            if not t.alive:
                continue
            color = COLORS[t.owner]
            w, h = (76, 68) if t.kind == "king" else (58, 58)
            rect = pygame.Rect(int(t.x - w / 2), int(t.y - h / 2), w, h)
            pygame.draw.rect(self.screen, COLORS["tower_dark"], rect.inflate(8, 8), border_radius=6)
            pygame.draw.rect(self.screen, COLORS["tower"], rect, border_radius=5)
            pygame.draw.rect(self.screen, color, (rect.x + 8, rect.y + 6, rect.w - 16, 14), border_radius=3)
            if t.kind == "king":
                pygame.draw.rect(self.screen, color, (rect.centerx - 14, rect.y - 20, 28, 24), border_radius=4)
                pygame.draw.circle(self.screen, COLORS["yellow"], (rect.centerx, rect.y - 9), 5)
            else:
                pygame.draw.rect(self.screen, color, (rect.centerx - 12, rect.y - 16, 24, 18), border_radius=3)
            self._draw_hp_bar(t.x, rect.y - 14, t.hp, t.max_hp, 64 if t.kind == "king" else 54)
            hp_text = self.small_font.render(str(int(max(0, t.hp))), True, COLORS["white"])
            self.screen.blit(hp_text, (rect.centerx - hp_text.get_width() // 2, rect.y - 34))

    def _draw_units(self):
        for u in sorted(self.env.units, key=lambda z: z.y):
            if not u.alive:
                continue
            team_color = COLORS[u.owner]
            x, y, s = int(u.x), int(u.y), int(u.size)
            rect = pygame.Rect(x - s // 2, y - s // 2, s, s)
            pygame.draw.ellipse(self.screen, (0, 0, 0, 70), (x - s // 2, y + s // 3, s, max(4, s // 3)))
            pygame.draw.rect(self.screen, team_color, rect.inflate(6, 6), border_radius=4)
            pygame.draw.rect(self.screen, u.color, rect, border_radius=3)
            if u.attack_range > 70:
                pygame.draw.line(self.screen, (30, 30, 30), (x, y), (x, y - 16 if u.owner == BLUE else y + 16), 3)
            self._draw_hp_bar(x, y - s // 2 - 12, u.hp, u.max_hp, max(24, s + 8))
            cost = CARD_SPECS[u.card_id].cost
            badge = pygame.Rect(x - 10, y - s // 2 - 30, 20, 18)
            pygame.draw.rect(self.screen, team_color, badge, border_radius=4)
            text = self.small_font.render(str(cost), True, COLORS["white"])
            self.screen.blit(text, (badge.centerx - text.get_width() // 2, badge.centery - text.get_height() // 2))

    def _draw_hp_bar(self, x: float, y: float, hp: float, max_hp: float, w: int):
        h = 6
        frac = max(0.0, min(1.0, hp / max_hp))
        bg = pygame.Rect(int(x - w / 2), int(y), w, h)
        fg = pygame.Rect(int(x - w / 2), int(y), int(w * frac), h)
        pygame.draw.rect(self.screen, COLORS["hp_bg"], bg)
        pygame.draw.rect(self.screen, COLORS["hp"], fg)

    def _draw_ui(self):
        minutes = int(max(0, self.env.time_left)) // 60
        seconds = int(max(0, self.env.time_left)) % 60
        self.screen.blit(self.mid_font.render(f"{minutes}:{seconds:02d}", True, COLORS["white"]), (WIDTH - 110, 48))
        self.screen.blit(self.small_font.render("Time Left", True, COLORS["white"]), (WIDTH - 118, 28))

        # 底部 UI 背板
        pygame.draw.rect(self.screen, (24, 82, 128), (120, 645, 760, 105), border_radius=8)
        pygame.draw.rect(self.screen, (30, 30, 35), (120, 645, 760, 105), 3, border_radius=8)

        pstate = self.env.players[BLUE]
        current_elixir = pstate.elixir

        # 大号实时圣水显示
        pygame.draw.circle(self.screen, COLORS["elixir"], (145, 704), 34)
        pygame.draw.circle(self.screen, (120, 25, 130), (145, 704), 34, 4)
        elixir_big = self.big_font.render(str(int(current_elixir)), True, COLORS["white"])
        self.screen.blit(elixir_big, (145 - elixir_big.get_width() // 2, 704 - elixir_big.get_height() // 2))
        elixir_float = self.small_font.render(f"{current_elixir:.1f}/10", True, COLORS["white"])
        self.screen.blit(elixir_float, (128, 736))

        # 当前 4 张手牌：这才是可选 action，不再是 8 张都能点。
        start_x, card_w, card_h, gap = 265, 96, 72, 14
        for slot, card_id in enumerate(pstate.hand):
            spec = CARD_SPECS[card_id]
            x = start_x + slot * (card_w + gap)
            rect = pygame.Rect(x, CARD_BAR_Y, card_w, card_h)
            selected = self.selected_slot == slot
            affordable = current_elixir >= spec.cost

            base_color = COLORS["card_selected"] if selected else COLORS["card"]
            pygame.draw.rect(self.screen, base_color, rect, border_radius=8)
            pygame.draw.rect(self.screen, (20, 20, 25), rect, 3, border_radius=8)

            if not affordable:
                overlay = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                overlay.fill((0, 0, 0, 95))
                self.screen.blit(overlay, rect.topleft)

            # 手牌 slot 编号，按键 1-4 对应这四张牌。
            slot_badge = pygame.Rect(rect.x + 5, rect.y + 5, 20, 18)
            pygame.draw.rect(self.screen, (18, 42, 72), slot_badge, border_radius=4)
            slot_surf = self.small_font.render(str(slot + 1), True, COLORS["white"])
            self.screen.blit(slot_surf, (slot_badge.centerx - slot_surf.get_width() // 2, slot_badge.centery - slot_surf.get_height() // 2))

            # 单位小方块预览
            pygame.draw.rect(self.screen, spec.color, (rect.centerx - 15, rect.y + 14, 30, 24), border_radius=4)

            name_color = COLORS["black"] if selected else COLORS["white"]
            if not affordable and not selected:
                name_color = (190, 190, 190)
            name_surf = self.small_font.render(spec.name[:9], True, name_color)
            self.screen.blit(name_surf, (rect.centerx - name_surf.get_width() // 2, rect.y + 43))

            # 每张手牌的圣水消耗
            pygame.draw.circle(self.screen, COLORS["elixir"], (rect.x + 18, rect.bottom - 13), 14)
            pygame.draw.circle(self.screen, (90, 20, 100), (rect.x + 18, rect.bottom - 13), 14, 2)
            cost_surf = self.font.render(str(spec.cost), True, COLORS["white"])
            self.screen.blit(cost_surf, (rect.x + 18 - cost_surf.get_width() // 2, rect.bottom - 13 - cost_surf.get_height() // 2))

            if selected:
                tag_text = f"Cost {spec.cost}"
                tag = self.small_font.render(tag_text, True, COLORS["black"])
                tag_rect = pygame.Rect(rect.centerx - tag.get_width() // 2 - 6, rect.y - 22, tag.get_width() + 12, 18)
                pygame.draw.rect(self.screen, COLORS["card_selected"], tag_rect, border_radius=6)
                self.screen.blit(tag, (tag_rect.x + 6, tag_rect.y + 2))

        # Next card：只显示，不可点击。模拟 CR 右侧下一张牌。
        next_card_id = pstate.next_card
        next_rect = pygame.Rect(724, CARD_BAR_Y, 72, 72)
        pygame.draw.rect(self.screen, (28, 56, 92), next_rect, border_radius=8)
        pygame.draw.rect(self.screen, (20, 20, 25), next_rect, 3, border_radius=8)
        next_label = self.small_font.render("Next", True, COLORS["white"])
        self.screen.blit(next_label, (next_rect.centerx - next_label.get_width() // 2, next_rect.y - 18))
        if next_card_id is not None:
            spec = CARD_SPECS[next_card_id]
            pygame.draw.rect(self.screen, spec.color, (next_rect.centerx - 13, next_rect.y + 15, 26, 22), border_radius=4)
            name_surf = self.small_font.render(spec.name[:7], True, COLORS["white"])
            self.screen.blit(name_surf, (next_rect.centerx - name_surf.get_width() // 2, next_rect.y + 43))
            pygame.draw.circle(self.screen, COLORS["elixir"], (next_rect.x + 14, next_rect.bottom - 12), 12)
            cost_surf = self.small_font.render(str(spec.cost), True, COLORS["white"])
            self.screen.blit(cost_surf, (next_rect.x + 14 - cost_surf.get_width() // 2, next_rect.bottom - 12 - cost_surf.get_height() // 2))

        # 圣水条
        ex, ey, ew, eh = 185, 735, 505, 14
        pygame.draw.rect(self.screen, (15, 35, 55), (ex, ey, ew, eh), border_radius=7)
        fill_w = int(ew * (current_elixir / 10.0))
        pygame.draw.rect(self.screen, COLORS["elixir"], (ex, ey, fill_w, eh), border_radius=7)
        for k in range(1, 10):
            tick_x = ex + int(ew * k / 10)
            pygame.draw.line(self.screen, (80, 80, 100), (tick_x, ey), (tick_x, ey + eh), 1)

        # 选中卡牌详情
        if self.selected_slot is not None and 0 <= self.selected_slot < len(pstate.hand):
            card_id = pstate.hand[self.selected_slot]
            spec = CARD_SPECS[card_id]
            affordable = current_elixir >= spec.cost
            panel = pygame.Rect(705, 718, 160, 32)
            pygame.draw.rect(self.screen, (18, 42, 72), panel, border_radius=8)
            pygame.draw.rect(self.screen, COLORS["card_selected"] if affordable else COLORS["red"], panel, 2, border_radius=8)
            status = "READY" if affordable else f"NEED {spec.cost - current_elixir:.1f}"
            selected_text = self.small_font.render(f"{spec.name} | Cost {spec.cost} | {status}", True, COLORS["white"])
            self.screen.blit(selected_text, (panel.x + 8, panel.y + 9))

        # 调试显示：当前手牌和循环队列，后续训练 harness 看 action mask 很有用。
        hand_names = ", ".join(CARD_SPECS[i].name for i in pstate.hand)
        next_name = CARD_SPECS[pstate.next_card].name if pstate.next_card is not None else "None"
        cycle_debug = self.small_font.render(f"Hand: {hand_names} | Next: {next_name}", True, (220, 220, 220))
        self.screen.blit(cycle_debug, (145, 632))

        if self.env.done:
            msg = "DRAW - press R to restart" if self.env.winner == "draw" else f"{self.env.winner.upper()} WINS - press R to restart"
            surf = self.big_font.render(msg, True, COLORS["yellow"])
            pygame.draw.rect(self.screen, (0, 0, 0), (WIDTH // 2 - surf.get_width() // 2 - 18, 325, surf.get_width() + 36, 56), border_radius=10)
            self.screen.blit(surf, (WIDTH // 2 - surf.get_width() // 2, 336))
        elif self.message_timer > 0:
            surf = self.font.render(self.message, True, COLORS["white"])
            pygame.draw.rect(self.screen, (0, 0, 0), (130, 8, surf.get_width() + 20, 24), border_radius=6)
            self.screen.blit(surf, (140, 11))

        controls = "1-4 select hand | click bottom half to deploy | A random deploy | R restart | ESC quit"
        self.screen.blit(self.small_font.render(controls, True, (210, 210, 210)), (145, 615))


def main():
    app = MiniRoyalePygameApp()
    app.run()


if __name__ == "__main__":
    main()
