"""
Streamlit-дашборд для прогноза цены квартиры с помощью CatBoost.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import Pool
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


class NumericScaler(BaseEstimator, TransformerMixin):
    """Масштабирует только числовые признаки, категориальные пропускает."""

    def __init__(self, numeric_features=None):
        self.numeric_features = numeric_features
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.scaler.fit(X[self.numeric_features])
        else:
            self.scaler.fit(X[:, : len(self.numeric_features)])
        return self

    def transform(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            X_scaled = X.copy()
            X_scaled[self.numeric_features] = self.scaler.transform(
                X[self.numeric_features]
            )
            return X_scaled
        else:
            X_new = X.copy()
            X_new[:, : len(self.numeric_features)] = self.scaler.transform(
                X[:, : len(self.numeric_features)]
            )
            return X_new


# Индексы категориальных признаков в DataFrame (0-16 числовые, 17-20 категориальные)
CAT_FEATURES_INDICES = [17, 18, 19, 20]


# =============================================================================
# Константы
# =============================================================================

NUMERIC_FEATURES = [
    "Minutes to metro",
    "Number of rooms",
    "Area",
    "Living area",
    "Kitchen area",
    "Floor",
    "Number of floors",
    "is_first_floor",
    "is_last_floor",
    "is_middle_floor",
    "floor_ratio",
    "living_to_area_ratio",
    "log_area",
    "log_living_area",
    "log_kitchen_area",
    "price_per_sqm",
]

CATEGORICAL_FEATURES = ["Apartment type", "Metro station", "Region", "Renovation"]

RENOVATION_MAP = {
    "Without renovation": 0,
    "Cosmetic": 1,
    "European-style renovation": 2,
    "Designer": 3,
}

RENOVATION_LABELS = [
    "Without renovation",
    "Cosmetic",
    "European-style renovation",
    "Designer",
]

# =============================================================================
# Кешированная загрузка модели и данных
# =============================================================================


@st.cache_data
def load_model():
    """Загружает обученный пайплайн и smearing factor."""
    try:
        pipeline = joblib.load("models/saved/best_pipeline.pkl")
        smearing = np.load("models/saved/smearing_factor.npy")
        return pipeline, smearing
    except OSError:
        st.error("Не удалось загрузить модель: файлы не найдены")
        return None, None


@st.cache_data
def load_reference_data():
    """Загружает справочные списки из исходных данных."""
    try:
        df = pd.read_csv("data/raw/data.csv")
        return {
            "metro_stations": sorted(df["Metro station"].dropna().unique().tolist()),
            "apartment_types": sorted(df["Apartment type"].dropna().unique().tolist()),
            "regions": sorted(df["Region"].dropna().unique().tolist()),
        }
    except OSError:
        st.error("Не удалось загрузить справочные данные: файл не найден")
        return {"metro_stations": [], "apartment_types": [], "regions": []}


# =============================================================================
# Feature engineering
# =============================================================================


def build_features(params, ref_data):
    """
    Создаёт DataFrame с 17 числовыми и 4 категориальными признаками
    из 11 пользовательских параметров.
    """
    floor = params["Floor"]
    num_floors = params["Number of floors"]
    area = params["Area"]
    living_area = params["Living area"]
    kitchen_area = params["Kitchen area"]

    # --- Числовые признаки (сначала базовые) ---
    features = {
        "Minutes to metro": [params["Minutes to metro"]],
        "Number of rooms": [params["Number of rooms"]],
        "Area": [area],
        "Living area": [living_area],
        "Kitchen area": [kitchen_area],
        "Floor": [floor],
        "Number of floors": [num_floors],
    }

    # --- Производные признаки ---
    features["is_first_floor"] = [int(floor == 1)]
    features["is_last_floor"] = [int(floor == num_floors)]
    features["is_middle_floor"] = [int((floor != 1) and (floor != num_floors))]
    features["floor_ratio"] = [floor / num_floors if num_floors > 0 else 0]
    features["living_to_area_ratio"] = [living_area / area if area > 0 else 0]
    features["log_area"] = [np.log1p(area)]
    features["log_living_area"] = [np.log1p(living_area)]
    features["log_kitchen_area"] = [np.log1p(kitchen_area)]
    features["price_per_sqm"] = [0.0]
    features["Renovation_encoded"] = [RENOVATION_MAP[params["Renovation"]]]

    df = pd.DataFrame(features)

    # --- Категориальные признаки ---
    df["Apartment type"] = [params["Apartment type"]]
    df["Metro station"] = [params["Metro station"]]
    df["Region"] = [params["Region"]]
    df["Renovation"] = [params["Renovation"]]

    return df


# =============================================================================
# Прогноз
# =============================================================================


def predict_price(pipeline, smearing, params, ref_data):
    """Возвращает прогноз цены в рублях."""
    features_df = build_features(params, ref_data)

    # Применяем скалер вручную (Pipeline не работает с Pool для cat_features)
    scaler = pipeline.named_steps["scaler"]
    cat_model = pipeline.named_steps["classifier"]

    # Скалируем только 16 числовых признаков (без Renovation_encoded)
    numeric_scaled = scaler.transform(features_df[NUMERIC_FEATURES])

    # Renovation_encoded — числовой, но не скалировался (обучен на 16 признаках)
    renovation_encoded = features_df[["Renovation_encoded"]].values

    # Создаём DataFrame в том же порядке, что и при обучении:
    # 16 скалированных числовых + Renovation_encoded + 4 категориальных
    combined = pd.DataFrame(numeric_scaled, columns=NUMERIC_FEATURES).reset_index(
        drop=True
    )
    combined["Renovation_encoded"] = renovation_encoded.ravel()
    for col in CATEGORICAL_FEATURES:
        combined[col] = features_df[col].values

    # Создаём Pool — CatBoost автоматически определит строковые столбцы
    test_pool = Pool(combined, cat_features=CATEGORICAL_FEATURES)

    y_pred_log = cat_model.predict(test_pool)
    price = np.expm1(y_pred_log[0]) * smearing
    return price


# =============================================================================
# Streamlit UI
# =============================================================================


def main():
    st.set_page_config(
        page_title="Прогноз цены квартиры",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🏠 Прогноз цены квартиры")
    st.caption("CatBoost-модель • RMSE = 8.71 млн руб.")

    # --- Загрузка модели ---
    pipeline, smearing = load_model()
    if pipeline is None:
        st.stop()

    ref_data = load_reference_data()

    # --- Сайдбар с параметрами ---
    st.sidebar.header("Параметры квартиры")

    col1, col2 = st.sidebar.columns(2)

    with col1:
        minutes_metro = st.number_input(
            "Minutes to metro", min_value=0, max_value=120, value=10, step=1
        )
        area = st.number_input(
            "Area (м²)", min_value=1, max_value=500, value=45, step=1
        )
        living_area = st.number_input(
            "Living area (м²)", min_value=1, max_value=300, value=25, step=1
        )
        kitchen_area = st.number_input(
            "Kitchen area (м²)", min_value=1, max_value=80, value=12, step=1
        )
        floor = st.number_input("Floor", min_value=1, max_value=100, value=5, step=1)

    with col2:
        num_floors = st.number_input(
            "Number of floors", min_value=1, max_value=100, value=17, step=1
        )
        num_rooms = st.number_input(
            "Number of rooms", min_value=0, max_value=10, value=2, step=1
        )
        renovation = st.selectbox(
            "Renovation",
            options=RENOVATION_LABELS,
            index=RENOVATION_LABELS.index("Cosmetic"),
        )
        apt_type = st.selectbox(
            "Apartment type",
            options=ref_data["apartment_types"],
        )
        metro = st.selectbox(
            "Metro station",
            options=ref_data["metro_stations"],
            index=0,
        )
        region = st.selectbox(
            "Region",
            options=ref_data["regions"],
        )

    # --- Валидация ---
    errors = []
    if floor > num_floors:
        errors.append("Floor не может быть больше Number of floors")
    if living_area > area:
        errors.append("Living area не может быть больше Area")
    if kitchen_area > living_area:
        errors.append("Kitchen area не может быть больше Living area")

    if errors:
        for err in errors:
            st.sidebar.error(err)

    # --- Прогноз ---
    params = {
        "Minutes to metro": minutes_metro,
        "Area": area,
        "Living area": living_area,
        "Kitchen area": kitchen_area,
        "Floor": floor,
        "Number of floors": num_floors,
        "Number of rooms": num_rooms,
        "Renovation": renovation,
        "Apartment type": apt_type,
        "Metro station": metro,
        "Region": region,
    }

    if not errors:
        price = predict_price(pipeline, smearing, params, ref_data)

        # --- Отображение результата ---
        st.markdown("---")
        st.subheader("Результат")

        price_formatted = f"{price:,.0f}".replace(",", " ")
        price_mln = price / 1_000_000

        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.metric(
                label="Прогноз цены",
                value=f"{price_mln:.1f} млн ₽",
                delta=None,
            )
        with col_b:
            st.markdown(f"**{price_formatted} ₽**")

        # --- Предупреждение о крайних значениях ---
        if price > 500_000_000:
            st.warning("⚠️ Прогноз превышает 500 млн ₽ — значение может быть неточным")
        elif price < 1_000_000:
            st.warning("⚠️ Прогноз ниже 1 млн ₽ — значение может быть неточным")

        # --- Описание параметров ---
        st.markdown("---")
        st.subheader("Использованные параметры")

        desc_col1, desc_col2 = st.columns(2)
        with desc_col1:
            st.markdown(f"**Minutes to metro:** {minutes_metro} мин")
            st.markdown(f"**Area:** {area} м²")
            st.markdown(f"**Living area:** {living_area} м²")
            st.markdown(f"**Kitchen area:** {kitchen_area} м²")
            st.markdown(f"**Floor:** {floor} / {num_floors}")
            st.markdown(f"**Number of rooms:** {num_rooms}")
        with desc_col2:
            st.markdown(f"**Renovation:** {renovation}")
            st.markdown(f"**Apartment type:** {apt_type}")
            st.markdown(f"**Metro station:** {metro}")
            st.markdown(f"**Region:** {region}")


if __name__ == "__main__":
    main()
