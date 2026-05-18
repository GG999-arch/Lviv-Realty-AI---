"""
============================================================
  Lviv Realty AI — Система прогнозування вартості квартири
  Автор: © Кисленко Анастасія
  Алгоритм: Поліноміальна регресія + нормалізація ознак
============================================================
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline

app = Flask(__name__)

# ── РАЙОНИ ──────────────────────────────────────────────
DISTRICTS = {
    "Центр":           {"code": 10, "type": "Бізнес-центр"},
    "Галицький":       {"code": 9,  "type": "Бізнес-центр"},
    "Личаківський":    {"code": 8,  "type": "Бізнес-квартал"},
    "Франківський":    {"code": 7,  "type": "Бізнес-квартал"},
    "Шевченківський":  {"code": 6,  "type": "Спальний"},
    "Сихів":           {"code": 5,  "type": "Спальний"},
    "Залізничний":     {"code": 4,  "type": "Спальний"},
    "Рясне":           {"code": 3,  "type": "Передмістя"},
    "Пасічна":         {"code": 2,  "type": "Передмістя"},
    "Окраїна":         {"code": 1,  "type": "Окраїна"},
}

# ── ГЕНЕРАЦІЯ НАВЧАЛЬНИХ ДАНИХ ───────────────────────────
np.random.seed(99)
N = 800

area         = np.random.uniform(20, 180, N)           # метраж
rooms        = np.clip(np.round(area/28 + np.random.normal(0,.4,N)), 1, 6)
total_floors = np.random.randint(3, 25, N)             # поверховість будинку
floor        = np.array([np.random.randint(1, tf+1) for tf in total_floors])  # поверх
build_year   = np.random.randint(1960, 2025, N)        # рік будівництва
has_lift     = (total_floors >= 5).astype(int)         # ліфт
has_parking  = np.random.randint(0, 2, N)              # паркінг
has_balcony  = np.random.randint(0, 2, N)              # балкон
district_k   = np.random.choice([1,2,3,4,5,6,7,8,9,10], N)

# Поверховий штраф: перший і останній поверхи дешевші
floor_ratio = floor / total_floors
floor_penalty = -np.abs(floor_ratio - 0.5) * 8000 + 4000  # середина — найдорожче
first_floor_penalty = (floor == 1).astype(int) * -6000
last_floor_penalty  = (floor == total_floors).astype(int) * -3000

# Рік будівництва: новобудова дорожча
age_bonus = np.clip((build_year - 1960) * 180, 0, 35000)

price = (
    area * 850
    + district_k * 9000
    + rooms * 2500
    + floor_penalty
    + first_floor_penalty
    + last_floor_penalty
    + age_bonus
    + has_lift    * 4000
    + has_parking * 8000
    + has_balcony * 2500
    + np.random.normal(0, 7000, N)
)
price = np.clip(price, 18000, 700000)

X_train = np.column_stack([
    area, rooms, floor, total_floors, build_year,
    has_lift, has_parking, has_balcony, district_k,
    floor / total_floors  # відносний поверх
])
y_train = price

# ── НАВЧАННЯ МОДЕЛІ ──────────────────────────────────────
model = Pipeline([
    ("poly",   PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler()),
    ("reg",    Ridge(alpha=1.0))
])
model.fit(X_train, y_train)
score = model.score(X_train, y_train)
print(f"✅ Модель навчена. R² = {score:.4f}")

# Курси валют (можна оновлювати)
USD_TO_EUR = 0.92
USD_TO_UAH = 41.5


# ── МАРШРУТИ ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html",
                           districts=list(DISTRICTS.keys()),
                           r2=round(score, 4))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json()

        area_v      = float(d["area"])
        rooms_v     = int(d["rooms"])
        floor_v     = int(d["floor"])
        tot_fl_v    = int(d["total_floors"])
        year_v      = int(d["build_year"])
        lift_v      = int(d["has_lift"])
        park_v      = int(d["has_parking"])
        balc_v      = int(d["has_balcony"])
        dist_name   = d["district"]

        # Валідація
        errors = []
        if not (10 <= area_v <= 300):    errors.append("Площа: 10–300 м²")
        if not (1 <= rooms_v <= 6):      errors.append("Кімнати: 1–6")
        if not (1 <= floor_v <= tot_fl_v): errors.append("Поверх не може бути більше поверховості будинку")
        if not (1 <= tot_fl_v <= 40):    errors.append("Поверховість: 1–40")
        if not (1900 <= year_v <= 2025): errors.append("Рік: 1900–2025")
        if dist_name not in DISTRICTS:   errors.append("Невідомий район")
        if errors:
            return jsonify({"error": " | ".join(errors)}), 400

        dk = DISTRICTS[dist_name]["code"]
        fl_ratio = floor_v / tot_fl_v

        X_in = np.array([[
            area_v, rooms_v, floor_v, tot_fl_v, year_v,
            lift_v, park_v, balc_v, dk, fl_ratio
        ]])
        pred_usd = max(18000, model.predict(X_in)[0])

        # Вплив факторів (для графіку)
        base_usd = max(18000, model.predict(np.array([[
            area_v, rooms_v, 5, 9, 2000,
            0, 0, 0, 5, 5/9
        ]]))[0])

        factor_area    = round((area_v - 60) * 850)
        factor_district= round((dk - 5) * 9000)
        factor_floor   = round(-abs(fl_ratio - 0.5) * 8000 + 4000 - abs(5/9 - 0.5)*8000 + 4000)
        factor_year    = round(max(0, (year_v - 2000) * 180))
        factor_extras  = round((lift_v*4000 + park_v*8000 + balc_v*2500))

        return jsonify({
            "usd":      int(round(pred_usd / 500) * 500),
            "eur":      int(round(pred_usd * USD_TO_EUR / 500) * 500),
            "uah":      int(round(pred_usd * USD_TO_UAH / 1000) * 1000),
            "usd_low":  int(round(pred_usd * 0.88 / 500) * 500),
            "usd_high": int(round(pred_usd * 1.12 / 500) * 500),
            "per_m2_usd": int(pred_usd / area_v),
            "r2":       round(score, 4),
            "district_type": DISTRICTS[dist_name]["type"],
            "factors": {
                "Площа":    factor_area,
                "Район":    factor_district,
                "Поверх":   factor_floor,
                "Рік":      factor_year,
                "Зручності":factor_extras,
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    print("=" * 50)
    print("  🏠 Lviv Realty AI")
    print("  http://localhost:5000")
    print("=" * 50)
    app.run(debug=False, host="0.0.0.0", port=5000)
