import pandas as pd
import streamlit as st

st.title('Предсказания цены')

base_file = st.file_uploader('Базовая выборка', type=['csv'])
new_file = st.file_uploader('Новая выборка', type=['csv'])

if base_file is None:
    base = pd.read_csv('data/base_pred.csv')
else:
    base = pd.read_csv(base_file)

if new_file is None:
    new = pd.read_csv('data/new_pred.csv')
else:
    new = pd.read_csv(new_file)


bp = base.columns[-1]
for c in ['pred','prediction','predicted','price_pred']:
    if c in base.columns:
        bp = c

np_ = new.columns[-1]
for c in ['pred','prediction','predicted','price_pred']:
    if c in new.columns:
        np_ = c

st.subheader('Базовая выборка')
c1, c2, c3, c4 = st.columns(4)
c1.metric('Объекты', len(base))
c2.metric('Среднее', round(float(base[bp].mean()), 1))
c3.metric('Медиана', round(float(base[bp].median()), 1))
c4.metric('Максимум', round(float(base[bp].max()), 1))
st.dataframe(base[bp].describe().to_frame('pred'))

bins = [0, 50, 100, 150, 200, 300, 500, 1000, 5000]
labels = ['1 0-50','2 50-100','3 100-150','4 150-200','5 200-300','6 300-500','7 500-1000','8 1000+']
base_hist = pd.cut(base[bp], bins, labels=labels).value_counts(sort=False)
st.bar_chart(base_hist)

st.subheader('Новая выборка')
d1, d2, d3, d4 = st.columns(4)
d1.metric('Объекты', len(new))
d2.metric('Среднее', round(float(new[np_].mean()), 1))
d3.metric('Медиана', round(float(new[np_].median()), 1))
d4.metric('Максимум', round(float(new[np_].max()), 1))
st.dataframe(new[np_].describe().to_frame('pred'))

new_hist = pd.cut(new[np_], bins, labels=labels).value_counts(sort=False)
st.bar_chart(new_hist)

st.subheader('Сравнение')
cmp = pd.DataFrame({
    'base': pd.cut(base[bp], bins, labels=labels).value_counts(normalize=True, sort=False),
    'new': pd.cut(new[np_], bins, labels=labels).value_counts(normalize=True, sort=False),
})
st.bar_chart(cmp, stack=False)

e1, e2 = st.columns(2)
e1.metric('Среднее base', round(float(base[bp].mean()), 1))
e2.metric('Среднее new', round(float(new[np_].mean()), 1), round(float(new[np_].mean() - base[bp].mean()), 1))

if 'price' in base.columns:
    mae = (base['price'] - base[bp]).abs().mean()
    st.write('MAE base', round(float(mae), 2))
if 'price' in new.columns:
    mae2 = (new['price'] - new[np_]).abs().mean()
    st.write('MAE new', round(float(mae2), 2))
