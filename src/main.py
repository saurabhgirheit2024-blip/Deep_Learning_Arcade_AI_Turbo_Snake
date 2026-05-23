import pygame
import cv2
import random
import math
import json
import os
import numpy as np
import atexit
from object_detection import GestureTracker

HIGH_SCORE_FILE = "highscore.json"

def load_high_score():
    if os.path.exists(HIGH_SCORE_FILE):
        try:
            with open(HIGH_SCORE_FILE, "r") as f:
                return json.load(f).get("high_score", 0)
        except (json.JSONDecodeError, KeyError, IOError) as e:
            print(f"Warning: Could not load high score: {e}")
    return 0

def save_high_score(score):
    with open(HIGH_SCORE_FILE, "w") as f:
        json.dump({"high_score": score}, f)

WIDTH = 1000
HEIGHT = 700
FPS = 60

# Colors
BG_COLOR = (15, 25, 15) # Very dark jungle green
WHITE = (255, 255, 255)
P1_COLOR = (50, 255, 50)
P1_DARK = (20, 150, 20)
P2_COLOR = (50, 200, 255)
P2_DARK = (20, 100, 150)
RED = (255, 50, 50)

class Particle:
    def __init__(self, x, y, color):
        self.x = x
        self.y = y
        self.vx = random.uniform(-6, 6)
        self.vy = random.uniform(-6, 6)
        self.life = 255
        self.color = color
        self.size = random.randint(3, 8)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.life -= 15
        self.size *= 0.95

    def draw(self, surface, offset_x, offset_y):
        if self.life > 0:
            intensity = max(0, min(255, self.life))
            c = (min(self.color[0] + intensity, 255), min(self.color[1] + intensity, 255), min(self.color[2] + intensity, 255))
            pygame.draw.circle(surface, self.color, (int(self.x) + offset_x, int(self.y) + offset_y), int(self.size))

class Snake:
    def __init__(self, start_pos, color, dark_color):
        # Start with 15 segments fully stretched out to the left so they don't instantly collide!
        self.segments = [(start_pos[0] - i * 10, start_pos[1]) for i in range(15)]
        self.color = color
        self.dark_color = dark_color
        self.dead = False
        self.score = 0
        self.base_speed = 5.0
        self.segment_dist = 10 # Distance between each smooth joint
        self.radius = 12
        self.is_shielded = False
        self.is_ai = False

    def update(self, target_x, target_y, is_pinched, is_fist):
        if self.dead: return
        self.is_shielded = is_fist
        
        hx, hy = self.segments[0]
        dx = target_x - hx
        dy = target_y - hy
        dist = math.hypot(dx, dy)
        
        # Boost mechanic
        current_speed = self.base_speed * (2.5 if is_pinched else 1.0)
        
        # Move head towards target
        if dist > current_speed:
            hx += (dx / dist) * current_speed
            hy += (dy / dist) * current_speed
        else:
            hx, hy = target_x, target_y
            
        self.segments[0] = (hx, hy)
        
        # Inverse Kinematics for realistic slithering body
        for i in range(1, len(self.segments)):
            prev_x, prev_y = self.segments[i-1]
            curr_x, curr_y = self.segments[i]
            
            sdx = prev_x - curr_x
            sdy = prev_y - curr_y
            sdist = math.hypot(sdx, sdy)
            
            if sdist > self.segment_dist:
                curr_x = prev_x - (sdx / sdist) * self.segment_dist
                curr_y = prev_y - (sdy / sdist) * self.segment_dist
                self.segments[i] = (curr_x, curr_y)

    def grow(self, amount=5):
        # Add segments at the tail
        for _ in range(amount):
            self.segments.append(self.segments[-1])

    def check_collisions(self):
        hx, hy = self.segments[0]
        # Wall collision
        if hx < 0 or hx > WIDTH or hy < 0 or hy > HEIGHT:
            self.dead = True
            return "Hit a Wall"
            
        # Self collision (skip first few segments to prevent neck collision)
        if not self.is_shielded:
            for i in range(10, len(self.segments)):
                sx, sy = self.segments[i]
                if math.hypot(hx - sx, hy - sy) < self.radius:
                    self.dead = True
                    return "Bit Your Tail"
        return None

    def draw(self, surface, offset_x, offset_y):
        if self.dead: return
        
        # Draw from tail to head so head renders on top
        for i in range(len(self.segments) - 1, -1, -1):
            x, y = self.segments[i]
            x += offset_x
            y += offset_y
            
            # Smooth taper at tail
            radius = self.radius
            if i > len(self.segments) - 5:
                radius = max(2, self.radius - (i - (len(self.segments) - 5)) * 2)
                
            color = self.color if i == 0 else self.dark_color
            
            # Apply Shield Aura effect
            if self.is_shielded:
                color = (min(255, color[0] + 50), min(255, color[1] + 100), min(255, color[2] + 150))
            
            pygame.draw.circle(surface, color, (int(x), int(y)), int(radius))
            
            # Draw realistic snake scales (Diamond pattern on the back)
            if i > 0 and i % 2 == 0:
                scale_color = (max(0, color[0]-20), max(0, color[1]-20), max(0, color[2]-20))
                pygame.draw.polygon(surface, scale_color, [
                    (x, y - radius//2),
                    (x + radius//2, y),
                    (x, y + radius//2),
                    (x - radius//2, y)
                ])
            
            if self.is_shielded and i % 3 == 0:
                # Draw outer cyan shield energy ring
                pygame.draw.circle(surface, (100, 255, 255), (int(x), int(y)), int(radius) + 2, 1)
            
            # Highlight/Glow for head
            if i == 0:
                pygame.draw.circle(surface, WHITE, (int(x), int(y)), int(radius), 2)
                # Draw simple eyes based on movement direction
                if len(self.segments) > 1:
                    nx, ny = self.segments[1]
                    angle = math.atan2(y - ny, x - nx)
                    eye_dist = radius * 0.6
                    eye_offset = math.pi / 4
                    ex1 = x + math.cos(angle + eye_offset) * eye_dist
                    ey1 = y + math.sin(angle + eye_offset) * eye_dist
                    ex2 = x + math.cos(angle - eye_offset) * eye_dist
                    ey2 = y + math.sin(angle - eye_offset) * eye_dist
                    pygame.draw.circle(surface, BG_COLOR, (int(ex1), int(ey1)), 3)
                    pygame.draw.circle(surface, BG_COLOR, (int(ex2), int(ey2)), 3)
                    
                    # Flickering forked tongue
                    if random.random() > 0.8:
                        tx1 = x + math.cos(angle) * (radius + 4)
                        ty1 = y + math.sin(angle) * (radius + 4)
                        tx2 = x + math.cos(angle + 0.3) * (radius + 12)
                        ty2 = y + math.sin(angle + 0.3) * (radius + 12)
                        tx3 = x + math.cos(angle - 0.3) * (radius + 12)
                        ty3 = y + math.sin(angle - 0.3) * (radius + 12)
                        pygame.draw.line(surface, RED, (x + math.cos(angle)*radius, y + math.sin(angle)*radius), (tx1, ty1), 2)
                        pygame.draw.line(surface, RED, (tx1, ty1), (tx2, ty2), 1)
                        pygame.draw.line(surface, RED, (tx1, ty1), (tx3, ty3), 1)


def draw_jungle_bg():
    bg = pygame.Surface((WIDTH, HEIGHT))
    bg.fill(BG_COLOR)
    for _ in range(12):
        start_x = random.choice([0, WIDTH])
        start_y = random.randint(0, HEIGHT)
        cur_x, cur_y = start_x, start_y
        thickness = random.randint(20, 40)
        for _ in range(12):
            next_x = cur_x + random.randint(30, 100) * (1 if start_x == 0 else -1)
            next_y = cur_y + random.randint(-50, 50)
            pygame.draw.line(bg, (10, 18, 10), (cur_x, cur_y), (next_x, next_y), thickness)
            for _ in range(3):
                if random.random() > 0.4:
                    lw, lh = random.randint(20, 45), random.randint(10, 20)
                    pygame.draw.ellipse(bg, (12, 22, 12), (next_x + random.randint(-30,30) - lw//2, next_y + random.randint(-30,30) - lh//2, lw, lh))
            cur_x, cur_y = next_x, next_y
            thickness = max(2, thickness - 4)
    for _ in range(50):
        pygame.draw.ellipse(bg, (18, 30, 18), (random.randint(0, WIDTH), random.randint(0, HEIGHT), random.randint(12, 25), random.randint(6, 12)))
    return bg

def draw_cyberpunk_bg():
    bg = pygame.Surface((WIDTH, HEIGHT))
    bg.fill((10, 5, 25))
    for x in range(0, WIDTH, 50):
        pygame.draw.line(bg, (30, 10, 60), (x, 0), (x, HEIGHT), 2)
    for y in range(0, HEIGHT, 50):
        pygame.draw.line(bg, (30, 10, 60), (0, y), (WIDTH, y), 2)
    for _ in range(30):
        px, py = random.randint(0, WIDTH), random.randint(0, HEIGHT)
        pygame.draw.circle(bg, (0, 255, 255), (px, py), 2)
        pygame.draw.line(bg, (0, 150, 150), (px, py), (px + random.randint(-30, 30), py + random.randint(-30, 30)), 1)
    return bg

def draw_ocean_bg():
    bg = pygame.Surface((WIDTH, HEIGHT))
    bg.fill((5, 15, 40))
    for _ in range(80):
        bx, by = random.randint(0, WIDTH), random.randint(0, HEIGHT)
        br = random.randint(4, 25)
        surf = pygame.Surface((br*2, br*2), pygame.SRCALPHA)
        pygame.draw.circle(surf, (100, 200, 255, 40), (br, br), br)
        pygame.draw.circle(surf, (150, 220, 255, 100), (br, br), br, 1)
        pygame.draw.circle(surf, (255, 255, 255, 200), (br + br//3, br - br//3), br//4)
        bg.blit(surf, (bx - br, by - br))
    return bg

def get_biome_bg(index):
    if index % 3 == 0: return draw_jungle_bg()
    if index % 3 == 1: return draw_cyberpunk_bg()
    return draw_ocean_bg()

def draw_food_item(surface, x, y, radius, biome_index):
    # Set colors based on the current biome
    if biome_index % 3 == 0:
        # Jungle Apple (Classic Red)
        base = (220, 30, 30)
        shadow = (150, 10, 10)
        highlight = (255, 150, 150)
        leaf = (50, 200, 50)
    elif biome_index % 3 == 1:
        # Cyberpunk Apple (Neon Magenta & Cyan)
        base = (255, 0, 255)
        shadow = (150, 0, 150)
        highlight = (255, 150, 255)
        leaf = (0, 255, 255)
    else:
        # Ocean Apple (Glowing Aqua)
        base = (50, 150, 255)
        shadow = (20, 80, 150)
        highlight = (200, 240, 255)
        leaf = (50, 255, 150)

    # Base apple shape
    pygame.draw.circle(surface, base, (int(x), int(y)), radius)
    pygame.draw.circle(surface, shadow, (int(x), int(y)), radius, 2)
    
    # White highlight arc for 3D glossy effect
    rect = (int(x - radius + 3), int(y - radius + 3), int(radius * 1.5), int(radius * 1.5))
    pygame.draw.arc(surface, highlight, rect, math.pi/2, math.pi, 2)
    
    # Stem
    pygame.draw.line(surface, (101, 67, 33), (int(x), int(y - radius + 2)), (int(x + 3), int(y - radius - 6)), 3)
    
    # Leaf
    pygame.draw.ellipse(surface, leaf, (int(x + 2), int(y - radius - 10), 10, 6))

def get_food_color(biome_index):
    if biome_index % 3 == 0: return RED
    if biome_index % 3 == 1: return (255, 0, 255)
    return (50, 150, 255)

def spawn_food():
    return (random.randint(50, WIDTH - 50), random.randint(50, HEIGHT - 50))

def init_sounds():
    pygame.mixer.init()
    sample_rate = 44100
    sounds = {}
    
    # 1. Eat Sound (High pitch chirp)
    duration = 0.1
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    freq = np.linspace(600, 1200, len(t))
    wave = 4096 * np.sin(2 * np.pi * freq * t)
    sounds['eat'] = pygame.sndarray.make_sound(np.column_stack((wave, wave)).astype(np.int16))
    sounds['eat'].set_volume(0.3)
    
    # 2. Crash Sound (White noise explosion)
    duration = 0.4
    wave = np.random.randint(-16384, 16384, int(sample_rate * duration))
    fade = np.linspace(1.0, 0.0, len(wave))
    wave = wave * fade
    sounds['crash'] = pygame.sndarray.make_sound(np.column_stack((wave, wave)).astype(np.int16))
    sounds['crash'].set_volume(0.4)
    
    # 3. Biome Shift (Deep Bass Drop)
    duration = 1.2
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    freq = np.linspace(400, 50, len(t))
    wave = 8192 * np.sin(2 * np.pi * freq * t)
    fade = np.linspace(1.0, 0.0, len(wave))
    wave = wave * fade
    sounds['biome'] = pygame.sndarray.make_sound(np.column_stack((wave, wave)).astype(np.int16))
    sounds['biome'].set_volume(0.5)

    return sounds

def run_game():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("🐍 AI Arcade: Smooth Snake")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 24, bold=True)
    
    sfx = init_sounds()

    tracker = GestureTracker()
    atexit.register(tracker.release) # Guarantee webcam is freed even on crash
    high_score = load_high_score()
    ai_enabled = False

    def reset_game():
        s1 = Snake((WIDTH // 3, HEIGHT // 2), P1_COLOR, P1_DARK)
        return [s1], [], 0, spawn_food(), False, ""

    snakes, particles, screen_shake, food, game_over, death_reason = reset_game()
    food_radius = 12
    biome_index = 0
    bg_surface = get_biome_bg(biome_index)

    running = True
    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r and game_over:
                    snakes, particles, screen_shake, food, game_over, death_reason = reset_game()
                    biome_index = 0
                    bg_surface = get_biome_bg(biome_index)
                    if ai_enabled:
                        s_ai = Snake((WIDTH - 100, HEIGHT // 2), (200, 50, 255), (120, 20, 150))
                        s_ai.is_ai = True
                        snakes.append(s_ai)
                if event.key == pygame.K_a and not game_over:
                    ai_enabled = not ai_enabled
                    if ai_enabled and len([s for s in snakes if not getattr(s, 'is_ai', False)]) <= 1:
                        s_ai = Snake((WIDTH - 100, HEIGHT // 2), (200, 50, 255), (120, 20, 150))
                        s_ai.is_ai = True
                        snakes.append(s_ai)
                    else:
                        snakes = [s for s in snakes if not getattr(s, 'is_ai', False)]

        # 1. Computer Vision Tracking
        hands_data, frame = tracker.get_hands_data()
        
        human_count = len([s for s in snakes if not getattr(s, 'is_ai', False)])
        if len(hands_data) == 2 and human_count == 1 and not game_over:
            s2 = Snake((2 * WIDTH // 3, HEIGHT // 2), P2_COLOR, P2_DARK)
            snakes.insert(1, s2)
        elif len(hands_data) < 2 and human_count == 2 and not game_over:
            # Remove human player 2
            snakes = [s for s in snakes if getattr(s, 'is_ai', False) or snakes.index(s) == 0]

        if not game_over:
            for i, hand in enumerate(hands_data):
                if i < len(snakes):
                    snake = snakes[i]
                    if getattr(snake, 'is_ai', False) or snake.dead: continue
                    
                    fx, fy = int(hand["x"] * WIDTH), int(hand["y"] * HEIGHT)
                    snake.update(fx, fy, hand["is_pinched"], hand.get("is_fist", False))
            
            # AI Logic Update
            for snake in snakes:
                if getattr(snake, 'is_ai', False) and not snake.dead:
                    hx, hy = snake.segments[0]
                    tx, ty = food[0], food[1]
                    dist_to_food = math.hypot(tx - hx, ty - hy)
                    # AI is smart: it boosts if the food is far, but slows down to turn accurately when close!
                    ai_boost = dist_to_food > 250
                    
                    # Basic Wall Avoidance
                    margin = 40
                    if hx < margin: tx += 200
                    if hx > WIDTH - margin: tx -= 200
                    if hy < margin: ty += 200
                    if hy > HEIGHT - margin: ty -= 200
                    
                    # Self-Collision Avoidance: lookahead along the path
                    move_dx = tx - hx
                    move_dy = ty - hy
                    move_dist = math.hypot(move_dx, move_dy)
                    if move_dist > 0:
                        # Check if any body segment is directly ahead
                        look_x = hx + (move_dx / move_dist) * 40
                        look_y = hy + (move_dy / move_dist) * 40
                        for seg in snake.segments[10:]:
                            if math.hypot(look_x - seg[0], look_y - seg[1]) < snake.radius * 2:
                                # Deflect perpendicular to the movement direction
                                tx += move_dy * 0.5
                                ty -= move_dx * 0.5
                                ai_boost = False # Slow down when dodging
                                break
                    
                    snake.update(tx, ty, ai_boost, False)
                    
            # Collision and Food Updates
            for i, snake in enumerate(snakes):
                if snake.dead: continue
                
                # Check Food Collision
                hx, hy = snake.segments[0]
                if math.hypot(hx - food[0], hy - food[1]) < snake.radius + food_radius:
                    sfx['eat'].play()
                    snake.grow(5)
                    snake.score += 10
                    screen_shake = 10
                    food = spawn_food()
                    f_color = get_food_color(biome_index)
                    for _ in range(25):
                        particles.append(Particle(hx, hy, f_color))
                        particles.append(Particle(hx, hy, snake.color))
                
                # Check Walls and Self
                reason = snake.check_collisions()
                if reason:
                    sfx['crash'].play()
                    if not death_reason:
                        death_reason = f"Player {i+1} {reason}!"
                    screen_shake = 25
                    for _ in range(40):
                        particles.append(Particle(hx, hy, RED))

            # Update real-time high score and Biome
            current_max = max((s.score // 10 for s in snakes), default=0)
            if current_max > high_score:
                high_score = current_max
                
            # Biome Transition
            new_biome = current_max // 5
            if new_biome > biome_index:
                sfx['biome'].play()
                biome_index = new_biome
                bg_surface = get_biome_bg(biome_index)
                screen_shake = 40 # Massive earthquake on biome shift

            # Check if all dead
            if all(s.dead for s in snakes) and snakes:
                if not game_over: # Just died this frame
                    save_high_score(high_score)
                game_over = True

        # Update Particles
        for p in particles[:]:
            p.update()
            if p.life <= 0:
                particles.remove(p)

        # Update Screen Shake
        offset_x = random.randint(-screen_shake, screen_shake) if screen_shake > 0 else 0
        offset_y = random.randint(-screen_shake, screen_shake) if screen_shake > 0 else 0
        if screen_shake > 0:
            screen_shake -= 1

        # 3. Rendering
        # Draw the professional dot grid background
        screen.blit(bg_surface, (0, 0))

        # Draw Food
        draw_food_item(screen, food[0] + offset_x, food[1] + offset_y, food_radius, biome_index)

        # Draw Snakes
        for snake in snakes:
            snake.draw(screen, offset_x, offset_y)

        # Draw Particles
        for p in particles:
            p.draw(screen, offset_x, offset_y)

        # Draw Targeting Indicators
        if not game_over:
            for i, hand in enumerate(hands_data):
                if i < len(snakes) and not snakes[i].dead:
                    snake = snakes[i]
                    fx, fy = int(hand["x"] * WIDTH), int(hand["y"] * HEIGHT)
                    pygame.draw.circle(screen, snake.color, (fx + offset_x, fy + offset_y), 6)
                    if hand["is_pinched"]:
                        pygame.draw.circle(screen, WHITE, (fx + offset_x, fy + offset_y), 12, 2)
                    
                    # Subtle guidance line
                    hx, hy = snake.segments[0]
                    pygame.draw.line(screen, (40, 40, 40), (hx + offset_x, hy + offset_y), (fx + offset_x, fy + offset_y), 1)

        # Draw Professional Score HUD
        for i, snake in enumerate(snakes):
            apple_count = snake.score // 10
            
            box_width = 130
            box_height = 46
            box_x = 20 + (i * 150)
            box_y = 20
            
            # Translucent Pill Panel
            hud = pygame.Surface((box_width, box_height), pygame.SRCALPHA)
            pygame.draw.rect(hud, (0, 0, 0, 160), (0, 0, box_width, box_height), border_radius=23)
            pygame.draw.rect(hud, snake.color + (180,), (0, 0, box_width, box_height), 2, border_radius=23)
            screen.blit(hud, (box_x, box_y))
            
            # Player Text
            lbl = "AI" if getattr(snake, 'is_ai', False) else f"P{i+1}"
            p_txt = font.render(lbl, True, snake.color)
            screen.blit(p_txt, (box_x + 20, box_y + 9))
            
            # Tiny Icon matches biome
            draw_food_item(screen, box_x + 75, box_y + 23, 9, biome_index)
            
            # Apple Count
            count_txt = font.render(f"{apple_count}", True, WHITE)
            screen.blit(count_txt, (box_x + 95, box_y + 9))

        # Draw High Score Panel (Top Center)
        hs_width = 140
        hs_height = 46
        hs_x = WIDTH // 2 - hs_width // 2
        hs_y = 20
        
        hs_hud = pygame.Surface((hs_width, hs_height), pygame.SRCALPHA)
        pygame.draw.rect(hs_hud, (0, 0, 0, 160), (0, 0, hs_width, hs_height), border_radius=23)
        pygame.draw.rect(hs_hud, (255, 215, 0, 180), (0, 0, hs_width, hs_height), 2, border_radius=23) # Gold border
        screen.blit(hs_hud, (hs_x, hs_y))
        
        hs_lbl = font.render("BEST", True, (255, 215, 0)) # Gold text
        screen.blit(hs_lbl, (hs_x + 20, hs_y + 9))
        
        draw_food_item(screen, hs_x + 95, hs_y + 23, 9, biome_index)
        
        hs_val = font.render(f"{high_score}", True, WHITE)
        screen.blit(hs_val, (hs_x + 115, hs_y + 9))

        if game_over:
            overlay = pygame.Surface((WIDTH, HEIGHT))
            overlay.set_alpha(180)
            overlay.fill((0, 0, 0))
            screen.blit(overlay, (0, 0))
            
            over_txt = font.render("GAME OVER! Press 'R' to Restart", True, RED)
            screen.blit(over_txt, (WIDTH//2 - over_txt.get_width()//2, HEIGHT//2 - 40))
            
            ai_hint = font.render("(Press 'A' to toggle AI Opponent)", True, (150, 150, 150))
            screen.blit(ai_hint, (WIDTH//2 - ai_hint.get_width()//2, HEIGHT//2 + 50))
            
            if death_reason:
                reason_font = pygame.font.SysFont("Arial", 22)
                reason_txt = reason_font.render(death_reason, True, WHITE)
                screen.blit(reason_txt, (WIDTH//2 - reason_txt.get_width()//2, HEIGHT//2 + 10))

        # Show Webcam Feed with Premium Border
        if frame is not None:
            frame = cv2.resize(frame, (200, 150))
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_surface = pygame.image.frombuffer(frame_rgb.tobytes(), frame_rgb.shape[1::-1], "RGB")
            
            # Default Camera Position (Top Right)
            cam_x = WIDTH - 215
            cam_y = 20
            
            # Dynamic Relocation: If apple is hidden behind the camera, move camera left!
            if food[0] > WIDTH - 250 and food[1] < 200:
                cam_x = 20
                cam_y = 80 # Place it neatly under the Player Score HUD
            
            # Subtle shadow for webcam
            pygame.draw.rect(screen, (5, 5, 10), (cam_x + 5, cam_y + 5, 200, 150), border_radius=8)
            # Draw video with rounded corners
            screen.blit(frame_surface, (cam_x, cam_y))
            # Clean border
            pygame.draw.rect(screen, (80, 90, 110), (cam_x, cam_y, 200, 150), 3, border_radius=8)

        pygame.display.flip()

    tracker.release()
    pygame.quit()

if __name__ == "__main__":
    run_game()
