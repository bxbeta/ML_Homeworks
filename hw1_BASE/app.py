import joblib
import pandas as pd
import streamlit as st 
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

artifacts = joblib.load(Path(__file__).parent / 'model.pickle')

model = artifacts['model']
encoder = artifacts['encoder']
feature_names = artifacts['feature_names']

st.title("HW1 BASE") 
st.title('Предсказание стоимости автомобиля')

tab1, tab2, tab3 = st.tabs([
    'EDA',
    'Предсказание стоимости',
    'Анализ модели'
])

with tab1:  
    df_train = pd.read_csv(Path(__file__).parent / 'train_clean.csv')
    numeric_cols = df_train.select_dtypes(include='number').columns.tolist()
    
    st.subheader('Зависимости между признаками')
    col1, col2 = st.columns(2)
    
    with col1:
        x = st.selectbox('Признак X', numeric_cols)
    with col2:
        y = st.selectbox('Признак Y', numeric_cols, 
                        index=numeric_cols.index('selling_price'))

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=df_train, x=x, y=y, alpha=0.4, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    
    st.subheader('Распределение стоимости')
    fig, ax = plt.subplots()
    sns.histplot(df_train['selling_price'], ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    
    st.subheader('Матрица корреляций')
    corr = df_train[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        corr,
        annot=True,
        cmap='coolwarm',
        fmt='.2f',
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

with tab2: 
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
        df = pd.concat([df.drop(columns=cat_cols), encoded], axis=1)
    
        df = df[feature_names] 
        prediction = model.predict(df)[0]
        
        st.metric('Предсказанная стоимость', f'{prediction:,.0f}')
        
        
    
with tab3:
    st.subheader('Коэффициенты модели Ridge')

    weights = pd.Series(
        model.coef_,
        index=feature_names
    ).sort_values()

    fig, ax = plt.subplots(figsize=(10, 8))

    weights.plot(kind='barh', ax=ax)
    ax.set_xlabel('Значение коэффициента')
    ax.axvline(0, color='black', linewidth=0.8)

    st.pyplot(fig)
    plt.close(fig)