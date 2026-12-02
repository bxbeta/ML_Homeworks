import joblib
import pandas as pd
import streamlit as st 
from pathlib import Path

artifacts = joblib.load(Path(__file__).parent / 'model.pickle')

model = artifacts['model']
encoder = artifacts['encoder']
feature_names = artifacts['feature_names']

st.title("HW1 BASE") 
st.title('Предсказание стоимости автомобиля')

st.subheader('Характеристики автомобиля')

data = {
    'year': st.number_input('Год выпуска', value=2015),
    'km_driven': st.number_input('Пробег (км)', value=50000),
    'mileage': st.number_input('Экономичность (км/л или км/кг)', value=20.0),'engine': st.number_input('Объём двигателя (см³)', value=1500),
    'max_power': st.number_input('Мощность (bhp)', value=100.0)
}

cat_cols = encoder.feature_names_in_.tolist() 

for col, categories in zip(cat_cols, encoder.categories_): 
    data[col] = st.selectbox(col, categories.tolist())

if st.button('Предсказать стоимость'):
    df = pd.DataFrame([data])
    encoded = encoder.transform(df[cat_cols])
    df = pd.concat([df.drop(columns=cat_cols, axis=1), encoded], axis=1)
    
    df = df[feature_names] 
    prediction = model.predict(df)[0]
    
    st.metric('Предсказанная стоимость', f'{prediction:,.0f}')
    