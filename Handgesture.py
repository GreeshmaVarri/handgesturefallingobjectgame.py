import cv2
import mediapipe as mp
import random
import time
import pygame
import numpy as np


# ---------- SOUND GENERATOR (NO FILES) ----------
def generate_sound(frequency=440, duration=0.2, volume=0.5):
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    wave = np.sin(2 * np.pi * frequency * t)
    audio = (wave * volume * 32767).astype(np.int16)
    return pygame.sndarray.make_sound(audio)


class FallingBallsGame:
    def __init__(self):
        # ---------- Initialize Sound ----------
        pygame.mixer.init(frequency=44100, size=-16, channels=1)

        self.green_sound = generate_sound(900, 0.12)     # high beep
        self.red_sound = generate_sound(300, 0.25)       # low buzz
        self.game_over_sound = generate_sound(150, 0.6)  # long low sound

        # ---------- MediaPipe ----------
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils

        # ---------- Camera ----------
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        ret, frame = self.cap.read()
        self.frame_height, self.frame_width = frame.shape[:2] if ret else (720, 1280)

        # ---------- Game State ----------
        self.score = 0
        self.balls = []
        self.hand_x = 0
        self.hand_y = 0
        self.last_spawn_time = time.time()
        self.spawn_interval = 1.0

    # ---------- Ball Logic ----------
    def create_ball(self):
        return {
            "x": random.randint(50, self.frame_width - 50),
            "y": 0,
            "radius": 30,
            "speed": random.randint(3, 8),
            "color": "green" if random.random() > 0.4 else "red"
        }

    def update_balls(self):
        for ball in self.balls[:]:
            ball["y"] += ball["speed"]

            if ball["y"] > self.frame_height + ball["radius"]:
                self.balls.remove(ball)
                continue

            distance = ((ball["x"] - self.hand_x) ** 2 +
                        (ball["y"] - self.hand_y) ** 2) ** 0.5

            if distance < ball["radius"] + 20:
                if ball["color"] == "green":
                    self.score += 10
                    self.green_sound.play()
                else:
                    self.score -= 5
                    self.red_sound.play()

                self.balls.remove(ball)

        if time.time() - self.last_spawn_time > self.spawn_interval:
            self.balls.append(self.create_ball())
            self.last_spawn_time = time.time()
            self.spawn_interval = max(0.5, self.spawn_interval - 0.01)

    # ---------- Drawing ----------
    def draw_balls(self, frame):
        for ball in self.balls:
            color = (0, 255, 0) if ball["color"] == "green" else (0, 0, 255)
            cv2.circle(frame, (ball["x"], ball["y"]), ball["radius"], color, -1)
            cv2.circle(frame, (ball["x"], ball["y"]), ball["radius"], (255, 255, 255), 2)

    def draw_ui(self, frame):
        cv2.putText(
            frame,
            f"Score: {self.score}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (0, 255, 0) if self.score >= 0 else (0, 0, 255),
            3
        )

        instructions = [
            "Move your hand to catch balls",
            "Green: +10 | Red: -5",
            "Press Q to quit | R to restart"
        ]

        y = self.frame_height - 90
        for text in instructions:
            cv2.putText(frame, text, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 30

        if self.hand_x > 0 and self.hand_y > 0:
            cv2.circle(frame, (self.hand_x, self.hand_y), 20, (255, 255, 0), -1)

    # ---------- Hand Tracking ----------
    def get_hand_center(self, hand_landmarks):
        palm = hand_landmarks.landmark[9]
        return int(palm.x * self.frame_width), int(palm.y * self.frame_height)

    # ---------- Reset ----------
    def reset_game(self):
        self.score = 0
        self.balls.clear()
        self.last_spawn_time = time.time()
        self.spawn_interval = 1.0

    # ---------- Main Loop ----------
    def run(self):
        print("FALLING BALLS GAME STARTED")

        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
                    self.hand_x, self.hand_y = self.get_hand_center(hand_landmarks)

            self.update_balls()
            self.draw_balls(frame)
            self.draw_ui(frame)

            cv2.imshow("Falling Balls Game", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                self.game_over_sound.play()
                time.sleep(0.6)
                break
            elif key in (ord("r"), ord("R")):
                self.reset_game()

        self.cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()
        print("Game Closed")


if __name__ == "__main__":
    FallingBallsGame().run()
