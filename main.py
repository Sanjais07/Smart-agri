"""
Smart Agriculture AI — FastAPI Backend
Algorithms:
  1. Thompson Sampling  → Sensor Placement      (NumPy)
  2. DRQN / LSTM        → Crop Yield Prediction (TensorFlow/Keras)
  3. DQN                → Smart Irrigation      (TensorFlow/Keras)
"""

import os, threading
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM as KerasLSTM
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

# ── Suppress TF logs ──────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel("ERROR")

app = FastAPI(title="Smart Agriculture AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

tf_lock = threading.Lock()

# ══════════════════════════════════════════════════════
# 1️⃣  THOMPSON SAMPLING — Sensor Placement
# ══════════════════════════════════════════════════════
N_ARMS   = 100
TRUE_BEST = 42          # arm with 85% reward prob (row 4, col 2)

ts_success = np.ones(N_ARMS, dtype=np.float64)
ts_failure = np.ones(N_ARMS, dtype=np.float64)
ts_iter    = 0


def ts_step(steps: int = 5):
    """Run `steps` Thompson Sampling pulls and return state."""
    global ts_iter
    for _ in range(steps):
        samples = np.random.beta(ts_success, ts_failure)
        chosen  = int(np.argmax(samples))
        prob    = 0.85 if chosen == TRUE_BEST else 0.20
        reward  = int(np.random.binomial(1, prob))
        if reward:
            ts_success[chosen] += 1
        else:
            ts_failure[chosen] += 1
        ts_iter += 1

    best = int(np.argmax(ts_success))
    conf = int(min(100, ts_success[best] / (ts_iter + 1) * 100 * 3))

    return {
        "best_arm":   best,
        "iterations": ts_iter,
        "success":    ts_success.tolist(),   # 100 values → heatmap
        "confidence": conf,
    }


# ══════════════════════════════════════════════════════
# 2️⃣  LSTM (DRQN-style) — Crop Yield Prediction
# ══════════════════════════════════════════════════════
TIMESTEPS = 10
FEATURES  = 5

lstm_model = Sequential([
    KerasLSTM(64, input_shape=(TIMESTEPS, FEATURES)),
    Dense(32, activation="relu"),
    Dense(1),
], name="lstm_yield")
lstm_model.compile(optimizer="adam", loss="mse")

X_buffer: list = []
y_buffer: list = []
lstm_epoch = 0


def lstm_step():
    """Generate one training sample, do 1 epoch, return prediction."""
    global lstm_epoch

    # Synthetic yield based on time + seasonality
    t     = lstm_epoch / 30.0
    y_val = float(
        np.clip(
            0.45 + 0.35 * np.sin(t) + 0.15 * np.sin(t * 2.3)
            + np.random.normal(0, 0.025),
            0.0, 1.0,
        )
    )
    x_val = np.random.rand(TIMESTEPS, FEATURES).astype(np.float32)

    X_buffer.append(x_val)
    y_buffer.append(y_val)

    n       = min(len(X_buffer), 64)
    X_train = np.array(X_buffer[-n:])
    y_train = np.array(y_buffer[-n:])

    with tf_lock:
        hist = lstm_model.fit(
            X_train, y_train, epochs=1, batch_size=min(32, n), verbose=0
        )
        loss = float(hist.history["loss"][0])
        pred = float(
            lstm_model.predict(
                x_val.reshape(1, TIMESTEPS, FEATURES), verbose=0
            )[0][0]
        )
        lstm_epoch += 1

    pred = float(np.clip(pred, 0.0, 1.0))
    rmse = float(abs(y_val - pred))
    conf = float(min(97.0, 50.0 + lstm_epoch * 0.15))

    return {
        "actual":     round(y_val, 3),
        "predicted":  round(pred,  3),
        "rmse":       round(rmse,  3),
        "epoch":      lstm_epoch,
        "confidence": round(conf,  1),
        "loss":       round(loss,  4),
    }


# ══════════════════════════════════════════════════════
# 3️⃣  DQN — Smart Irrigation
# ══════════════════════════════════════════════════════
STATE_SIZE  = 4
ACTION_SIZE = 4

dqn_model = Sequential([
    Dense(24, input_dim=STATE_SIZE, activation="relu"),
    Dense(24, activation="relu"),
    Dense(ACTION_SIZE, activation="linear"),
], name="dqn_irrigation")
dqn_model.compile(loss="mse", optimizer="adam")

dqn_episode = 0
dqn_rewards: list = []
epsilon = 1.0
EPSILON_DECAY = 0.998
EPSILON_MIN   = 0.05


def dqn_step():
    """One DQN episode: observe state → pick action → get reward → fit."""
    global dqn_episode, epsilon

    moisture = float(np.random.rand())
    temp     = float(np.random.rand())
    humidity = float(np.random.rand())
    sunlight = float(np.random.rand())
    state    = np.array([[moisture, temp, humidity, sunlight]], dtype=np.float32)

    with tf_lock:
        q_values = dqn_model.predict(state, verbose=0)[0]

    # Epsilon-greedy exploration
    if np.random.rand() < epsilon:
        action = int(np.random.randint(ACTION_SIZE))
    else:
        action = int(np.argmax(q_values))

    # Reward function (matches original Python script)
    if moisture < 0.3 and action == 3:
        reward = 10
    elif moisture > 0.8 and action == 0:
        reward = 5
    elif moisture < 0.5 and action == 0:
        reward = -5
    else:
        reward = -2 + action

    # Q-update
    target          = q_values.copy()
    target[action]  = reward
    with tf_lock:
        dqn_model.fit(
            state, target.reshape(1, ACTION_SIZE), epochs=1, verbose=0
        )

    dqn_episode  += 1
    epsilon       = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
    dqn_rewards.append(reward)

    avg     = float(np.mean(dqn_rewards[-50:]))
    weather = "rainy" if np.random.rand() < 0.15 else "sunny"

    return {
        "episode":     dqn_episode,
        "action":      action,
        "avg_reward":  round(avg, 2),
        "reward":      reward,
        "moisture":    round(moisture, 3),
        "temperature": round(20.0 + temp * 20.0, 1),
        "humidity":    round(humidity, 3),
        "sunlight":    round(sunlight, 3),
        "weather":     weather,
        "epsilon":     round(epsilon, 3),
        "q_values":    q_values.tolist(),
    }


# ══════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/animated_drone.glb")
def get_drone_glb():
    return FileResponse(
        os.path.join(BASE_DIR, "animated_drone.glb"),
        media_type="model/gltf-binary",
    )


@app.post("/api/step")
def step():
    """Single simulation tick — called by frontend every ~1.2 s."""
    ts   = ts_step(steps=5)
    lstm = lstm_step()
    dqn  = dqn_step()
    return {"ts": ts, "lstm": lstm, "dqn": dqn}


@app.post("/api/reset")
def reset():
    global ts_success, ts_failure, ts_iter
    global X_buffer, y_buffer, lstm_epoch
    global dqn_episode, dqn_rewards, epsilon

    ts_success[:] = 1.0
    ts_failure[:] = 1.0
    ts_iter = 0

    X_buffer.clear()
    y_buffer.clear()
    lstm_epoch = 0

    dqn_episode = 0
    dqn_rewards.clear()
    epsilon = 1.0

    # Re-initialise model weights
    with tf_lock:
        lstm_model.set_weights(
            [np.random.randn(*w.shape) * 0.1 for w in lstm_model.get_weights()]
        )
        dqn_model.set_weights(
            [np.random.randn(*w.shape) * 0.1 for w in dqn_model.get_weights()]
        )

    return {"status": "ok"}


# ── Entry point ───────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("\n🌾  Smart Agriculture AI — FastAPI server starting...")
    print("   Open  http://localhost:8000  in your browser\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
