import pickle
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

@st.cache_resource
def load_model():
    with open("model.pickle", "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    train_url = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
    test_url = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_test.csv"

    train = pd.read_csv(train_url)
    test = pd.read_csv(test_url)
    return train, test


data = load_model()
model = data["model"]
encoder = data["encoder"]
columns = data["columns"]
medians = data["medians"]

df_train, df_test = load_data()

df_train = df_train.drop_duplicates(
    subset=df_train.columns.drop("selling_price"),
    keep="first"
)

cat_columns = ["fuel", "seller_type", "transmission", "owner", "seats"]


# Подготовка данных такая же, как при обучении
def prepare_features(df):
    df = df.copy()

    for column in ["mileage", "engine", "max_power"]:
        df[column] = pd.to_numeric(
            df[column].astype(str).str.split().str[0],
            errors="coerce"
        )

    df = df.fillna(medians)
    df["engine"] = df["engine"].astype(int)
    df["seats"] = df["seats"].astype(int)

    encoded = encoder.transform(df[cat_columns])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(cat_columns),
        index=df.index
    )

    df = df.drop(
        columns=cat_columns + ["name", "torque", "selling_price"],
        errors="ignore"
    )

    df = pd.concat([df, encoded_df], axis=1)
    return df[columns]


st.title("Предсказание стоимости автомобилей")
st.write("Анализ данных и предсказание цены с помощью Ridge-регрессии")


# 1. Средняя цена по году выпуска
st.header("Анализ данных")

st.subheader("1. Средняя цена по году выпуска")

avg_year = df_train.groupby("year")["selling_price"].mean()

fig, ax = plt.subplots(figsize=(9, 4))
avg_year.plot(ax=ax)
ax.set_xlabel("Год выпуска")
ax.set_ylabel("Средняя цена")
ax.grid(alpha=0.3)
st.pyplot(fig)
plt.close(fig)

st.write("График показывает, как меняется средняя стоимость автомобилей в зависимости от года выпуска.")


# 2. Средняя цена по типу топлива
st.subheader("2. Средняя цена по типу топлива")

avg_fuel = df_train.groupby("fuel")["selling_price"].mean()

fig, ax = plt.subplots(figsize=(9, 4))
avg_fuel.plot(kind="bar", ax=ax)
ax.set_xlabel("Тип топлива")
ax.set_ylabel("Средняя цена")
ax.tick_params(axis="x", rotation=0)
st.pyplot(fig)
plt.close(fig)

st.write("На графике можно сравнить среднюю стоимость автомобилей с разными типами топлива.")


# 3. Цена и мощность двигателя
st.subheader("3. Зависимость цены от мощности двигателя")

df_power = df_train.copy()

df_power["max_power"] = pd.to_numeric(
    df_power["max_power"].str.split().str[0],
    errors="coerce"
)

fig, ax = plt.subplots(figsize=(9, 4))
ax.scatter(
    df_power["max_power"],
    df_power["selling_price"],
    alpha=0.3
)
ax.set_xlabel("Мощность двигателя")
ax.set_ylabel("Цена")
st.pyplot(fig)
plt.close(fig)

st.write("На графике видно, как стоимость автомобиля связана с мощностью двигателя.")


# 4. Реальные цены и предсказания
st.subheader("4. Реальные цены и предсказания модели")

X_test = prepare_features(df_test)
y_test = df_test["selling_price"]

y_pred = model.predict(X_test)

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(y_test, y_pred, alpha=0.3)

limit = max(y_test.max(), y_pred.max())
ax.plot([0, limit], [0, limit], "r--")

ax.set_xlabel("Реальная цена")
ax.set_ylabel("Предсказанная цена")
st.pyplot(fig)
plt.close(fig)

st.write("Чем ближе точки к красной линии, тем точнее предсказания модели.")


# 5. Предсказание для нового автомобиля
st.header("Предсказание стоимости")

st.write("Введите характеристики автомобиля:")

with st.form("car_form"):
    year = st.number_input("Год выпуска", 1990, 2026, 2015)
    km_driven = st.number_input("Пробег (км)", min_value=0, value=50000)
    mileage = st.number_input(
        "Экономичность (км/л)", min_value=0.0, value=20.0
    )
    engine = st.number_input(
        "Объём двигателя (см³)", min_value=1, value=1200
    )
    max_power = st.number_input(
        "Мощность двигателя (bhp)", min_value=0.0, value=80.0
    )

    fuel = st.selectbox("Тип топлива", encoder.categories_[0].tolist())
    seller_type = st.selectbox(
        "Тип продавца", encoder.categories_[1].tolist()
    )
    transmission = st.selectbox(
        "Коробка передач", encoder.categories_[2].tolist()
    )
    owner = st.selectbox(
        "Предыдущие владельцы", encoder.categories_[3].tolist()
    )
    seats = st.selectbox(
        "Количество мест", encoder.categories_[4].tolist()
    )

    submitted = st.form_submit_button("Предсказать цену")


if submitted:
    car = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "seats": seats
    }])

    car = prepare_features(car)
    prediction = model.predict(car)[0]

    if prediction < 0:
        st.warning("Для таких характеристик не удалось получить корректный прогноз.")
    else:
        st.success(f"Предсказанная стоимость: {prediction:,.0f} ₽".replace(",", " "))


# 6. Коэффициенты Ridge
st.header("Коэффициенты модели")

coefficients = pd.Series(model.coef_, index=columns)
coefficients = coefficients.sort_values()

fig, ax = plt.subplots(figsize=(9, 8))
coefficients.plot(kind="barh", ax=ax)
ax.set_xlabel("Значение коэффициента")
ax.set_title("Коэффициенты Ridge-регрессии")
st.pyplot(fig)
plt.close(fig)

st.caption("Прогноз приблизительный")
